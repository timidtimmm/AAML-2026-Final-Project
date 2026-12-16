# BERT-Medium NPU 交接文件

更新日期：2026-12-16 早上　板子上的基準：`npu_1215e_sw`（12/16 的兩包還沒上板）

## 000. 12/16 早上更新（兩包，各自可以單獨套用、單獨退回）先看這裡

起點是 `npu_1215e_sw`。數字都是 RTL 模擬，加 `SIM_FILL=5 SIM_WLAT=45 SIM_LAT_MIN=25 SIM_LAT_MAX=40`（每筆 cycles，× 10⁷）：

| | 第 0 筆 | 第 1 筆 | 第 2 筆 | 第 3 筆 | 第 4 筆 | 5 筆合計 | 結果 |
|---|---|---|---|---|---|---|---|
| 起點（`npu_1215e_sw`） | 7.070 | 6.860 | 6.892 | 6.928 | 7.007 | 34.76 | 5/5 |
| 只套包 1（軟體） | 6.918 | 6.859 | 6.891 | 6.928 | 7.008 | 34.60 | 5/5 |
| 只套包 2（NPU） | 6.533 | 6.322 | 6.354 | 6.390 | 6.469 | 32.07 | 5/5 |
| 包 1 + 包 2 | 6.380 | 6.320 | 6.352 | 6.389 | 6.469 | 31.91 | 5/5 |

板子目前約是模擬的 1.11 倍（7.6～7.9 vs 6.86～7.07），照這個比例，兩包都套之後板子上約 7.0～7.1 × 10⁷（65 MHz 約 1.08～1.10 s）。**要上板確認。**

### 包 1：planner 初始化移到 Prepare（純軟體，`npu_1216a_sw`）

先確認了兩件事才做：
- `tflm_runner.cc` 只在 `interpreter.Invoke()` 前後讀 `mcycle`；`AllocateTensors()`（所有 op 的 Prepare）在計時之外，整個程式只跑一次，5 筆共用。
- Prepare 階段拿得到 planner 要的東西：eval tensor（dims、常數的 data）在 `StartModelAllocation` 就建好；`builtin_data` 在 Init 之前就解析好；ADD / MUL 的 `OpDataAdd` / `OpDataMul`、SOFTMAX 的 `SoftmaxParams` 在各自的 Prepare 填好。非常數 tensor 的 data 指標要到 `FinishModelAllocation` 才定，但 planner 只有 mask 會讀值，而 mask 本來就要每筆輸入才知道。

做法（`bert_plan.cc`）：
- `Install()` 除了包 `invoke`，也包 `prepare`。最後一個被包的 node 做完 Prepare 後（`AfterPrepare()`）：跑 `StaticInit()`、算出 `g_fin_at`、建好「C 不成立（L = 125）」的計畫，存起來。
- 原本的 `Build(flags)` 拆成 `ComputeL()`（讀 mask，算 C 的 L）和 `BuildL(flags, L)`（不讀任何值）。
- `Finalize()`（每筆 Invoke）：key 和上一筆一樣 → 沿用（同原本）；否則算 `ComputeL()`，L = 125 而且 enable bits、`fin_at` 和 Prepare 時一樣 → 直接用 Prepare 建好的計畫；其他情況照原本 7 → 6 → 2 → 0 的順序當場建。結果和原本逐位元相同。
- 開關：`bert_plan.h` 的 `NPU_PLAN_IN_PREPARE`（預設 1，設 0 回到原本的寫法）。
- README 加了「Prepare 階段做的處理」一節（助教要求）。

效果：只有第 0 筆變快（−1.52 × 10⁶，−2.1%），之後幾筆原本就沿用 plan，不變。

驗證：host `./bert_host run`（5/5，`plan: ... prepared=1`）、`cmp 40`（0 / 40 不一致）、`fuzz 20`；RTL 模擬 5/5。

退回：`git checkout` 這 4 個檔：`Platform/sw/project/bert_plan.cc`、`bert_plan.h`、`README.md`、`host_sim/host_main.cc`（只多印 `prepared`），或把 `NPU_PLAN_IN_PREPARE` 設成 0。

### 包 2：GEMM 一拍兩列，乘法全部放進 DSP（`npu_1216b_hw`，要重新合成）

> **12/16 早上第一次合成的問題（已修，`npu_1216c_hw`）**：timing 沒過（WNS −0.665 ns reset recovery、clk_out2 −0.426 ns，最慢的在 CPU），NPU LUT 16,157 → 21,428，其中 LUTRAM 11,638，RAMB18 52 → 36。
> 原因：C_mem 寫成兩個寫入敘述（a 列、b 列各一個），Vivado 當成兩個寫入 port，推不成 BRAM，16 條 lane 的 C_mem 全部變成 distributed RAM（正好 16 個 RAMB18）。
> 修法：C 只留一個寫入敘述，`cw_en` / `cw_addr` / `cw_data` 先存一拍再寫（RUN 管線多 1 拍，`RS_DRAIN` 改等 12 拍）；f / l / m / oa / ob / vb 標籤和 `dual_r` / `run_inc` / `binit` 都移出 async reset（只有 v1～v9 接 reset），DSP 前後的暫存器都沒有 reset。
> 預期：RAMB18 回到 52、RAMB36 不變、LUTRAM 回到原本的量、NPU LUT 約 1.0～1.1 萬（上次 21,428 − 11,638 = 9,790 是非 LUTRAM 的部分）、DSP 159。

**軟體不用改**，RUN 指令的意思完全一樣（只是比較快）。改的只有 `NPU.v`（和 `tb_npu.v`）。

做法：
- **一拍算兩列**：第 m 列從 X_mem 的 B port 讀（原本就這樣），第 m+1 列從 **A port** 讀。A port 原本只給 loader 寫；RUN 的時候 loader 一定不會寫 X（LOAD_X 要等 RUN 做完），所以拿來讀，位址直接用暫存器 `x_widx`（不經過 mux，避開 REQP-1962）。**BRAM 數量不變**（X 還是 32K word，排列方式也不變）。
- 兩列共用同一對 W word，所以 **W 的讀取量、W_mem 都不變**。
- **一個 DSP 做兩個 int8 乘法**：把兩列同一個 k 的 X 打包成 `xa·2^16 + xb`（25 bit，全部 lane 共用，只算一次），乘上 W 的 byte：`(xa·2^16 + xb)·w = (xa·w)·2^16 + xb·w`。每條 lane 8 個 DSP48E1，兩兩用 PCIN 串接成 4 組，第 1 個加常數 BETA = 32640：
  `p = (xa0·w0 + xa1·w1)·2^16 + (xb0·w0 + xb1·w1 + BETA)`。兩個乘積的和在 [−32512, 32768]，加上 BETA 後在 [128, 65408]，所以 `p[15:0]` 一定是 b 列的和 + BETA（不會借位），`p[32:16]` 是 a 列的和，**完全精確**（所有 int8 都成立，不只 −128 的情況）。b 列累加器從 `binit = −4·BETA·Kw_r` 開始，扣回 BETA。
- **原本的 128 個 LUT 乘法器全部拿掉**，改成 128 個 DSP（每拍 256 MAC，原本 128）。
- DSP 的暫存器：AREG = 1、BREG = 2、PREG = 1；每組第 1 個 MREG = 0（加常數），第 2 個 MREG = 1（加 PCIN）。都沒有 reset，Vivado 才會收進 DSP。模組 `npu_dsp_pair` 有 `(* use_dsp = "yes" *)`。
- C_mem：兩列同時做完，a 列在第 10 拍寫，b 列先放 `hold_b`、第 11 拍寫（只有一個寫入敘述，位址 / 資料先存一拍）（Kw_r ≥ 2 時下一列至少 2 拍後才做完，不會撞）。**C_mem 不加 BRAM**。
- Kw = 2（Kw_r = 1）時自動退回一拍一列。M 是奇數時，最後一對的 b 列不寫（送 0 進去）。全 1 列可能在 a 或 b，各自處理。
- RUN 管線從 6 拍變 11 拍（只影響每次 RUN 結束時多等幾拍），`RS_DRAIN` 改等 12 拍。

資源（Vivado 還沒跑，下面是估計）：
- DSP：NPU 31 → **約 159**（板子 240 個）。
- LUT：拿掉 128 個 8×8 LUT 乘法器，加上 4 個加 4 個的加法、兩個 32 bit 累加器、`hold_b` 的 mux。用 Yosys、兩邊都不用 DSP、DSP 那組當黑盒比較：NPU 的 LUT 約 47.4k → 27.1k（Yosys 的 LUT 乘法器比 Vivado 大很多，所以實際減少的量會小很多，但一定是減少）。
- BRAM：Yosys 兩邊都是 54 個 RAMB18 + 50 個 RAMB36，**不變**。X_mem 從 simple dual port 變成 true dual port（A port 讀寫、B port 讀），寬度 32 bit，BRAM 數量不變。
- 新的 fabric 路徑：打包的 25 bit 加法（一個暫存器到一個暫存器）、DSP 輸出 4 個相加（和原本 `sa` / `sb` 差不多）、32 bit 累加。

驗證：
- `tb_npu.v`（iverilog）**ALL PASS**，0 個錯誤：原本的隨機 GEMM（含 M 奇數、Kw = 2、全 1 列、W 全 1、非同步雙緩衝）、requant、VEC、SMX；新增 3 種壓 DSP 打包範圍的資料：全部 −128、只用 ±127 / −128 / ±1 / 0 這類極端值、X 全 127 且 W 全 −128。也加了量 RUN 時間（第一個 READ_C 要等多久）。
- RTL 模擬（真實 CPU + NPU）：只套包 2（舊軟體）5/5、兩包都套 5/5，數字見上表。GEMM 從約 38% 的時間少掉約 0.54 × 10⁷。

**上板要看的**：
1. `make prog` 之後看 utilization：**DSP 應該變成約 160 個左右、LUT 應該下降**。如果 DSP 沒有增加、LUT 反而大增，就是 Vivado 沒把 `npu_dsp_pair` 放進 DSP，請退回。
2. timing：WNS、WHS ≥ 0。DSP 裡的路徑都有暫存器；要注意的是 X_mem A port 的讀取（新的）和 `xpk` 打包到 DSP A port 的走線（扇出 16 條 lane）。
3. `make run` 5/5 PASS。

退回：`git checkout Platform/hw/srcs/NPU.v`（和 `host_sim/tb/tb_npu.v`）再 `make prog`。軟體不用動。

### 接下來
- 兩包上板後，用 `SIM_PROF` 重新 profile：GEMM 算力加倍之後，GEMM 的瓶頸應該變成 CPU 讀回 requant 結果（QSTART FIFO）。

## 00. 12/15 晚上更新（板子實測之後）先看這裡

### 板子上的現況（commit `5779d81`，65 MHz）

| | 每筆 cycles | 每筆時間 | 結果 |
|---|---|---|---|
| `2d52306` | 3.19 × 10⁸ | 4.9 s | 5/5 PASS |
| `5779d81` | 9.07 × 10⁷（第 1 筆 9.25 × 10⁷） | 1.40 s | 5/5 PASS |

Timing：WNS +0.084 ns、WHS +0.011 ns。最慢的路徑在 MIG 的溫度監控電路（不能改），所以**時脈沒有空間再往上拉**。

`5779d81` 修好了一個只有板子上才會出現的 bug：`runtime/linker.ld` 沒有收 `.sbss`（8 byte 以下的全域變數），開機時沒被清成 0。`bert_plan` 的旗標因此一開始就是亂的，planner 沒啟動（NPU 呼叫 178 次，正常是 70 次），速度慢了將近一倍，結果卻還是對的。RTL 模擬的記憶體一開始全是 0，所以抓不到。

### RTL 模擬現在可以對準板子

`sim_main.cpp` 新增兩個選項：

| 選項 | 作用 |
|---|---|
| `SIM_FILL=<seed>` | 載入程式前把 DDR 填滿隨機值（像板子開機），抓「以為記憶體是 0」的 bug |
| `SIM_WLAT=<cycles>` | DDR 寫入的回應延遲；寫入的資料要等回應才真的進記憶體，在那之前讀到的是舊資料 |

`SIM_LAT_MIN=25 SIM_LAT_MAX=40 SIM_WLAT=45` 跑 `5779d81` 得到第 1 筆 9.14 × 10⁷，板子是 9.25 × 10⁷，誤差約 1%。以前不加 `SIM_WLAT` 的 7.34 × 10⁷ 少算了 20%。

```bash
cd host_sim/rtl_sim
SIM_FILL=5 SIM_WLAT=45 SIM_LAT_MIN=25 SIM_LAT_MAX=40 SIM_UART_CYCLES=0 \
  make run BIN=../../Platform/build/sw/main.bin CYCLES=600000000
```

### 找到的瓶頸：D-cache 每寫回一條 line 都要等 DDR 回應

把 `SIM_WLAT` 從 0 調到 45，每筆多了約 1.8 × 10⁷ cycles，大部分在 VEC 讀回（+0.96 × 10⁷）和 GEMM 讀回。原因是 `dcache_pro.v` 換掉一條 dirty line 時，要等 DDR 的寫入回應（B channel）回來，才開始讀新的 line。element-wise 和 GEMM 的輸出每 32 byte 就要等一次。

### 這次的修改

**A. 軟體（不用重做 bitstream，結果逐位元相同）**

| 修改 | 檔案 | 效果（模擬，含 `SIM_WLAT=45`） |
|---|---|---|
| RSQRT：同一次呼叫裡，同一個輸入值只算一次（輸出只由輸入的 byte 和這個 op 的常數決定） | `tflm_patches/.../micro/kernels/elementwise.cc`（新增） | 0.71 → 0.18 × 10⁶ |
| MEAN 的 float 收尾：結果是「總和」的單調函數，記下每個輸出值看過的最小、最大總和，落在中間的直接用，不必再算 float | `reference/reduce.h`、`fast_ops.h` 的 `MeanCache` | 第 1 筆就省約 2 × 10⁶，之後幾筆省更多 |

合計：第 1 筆 9.14 → 8.93 × 10⁷，第 2 筆起 8.98 → 8.69 × 10⁷（約 −3%）。host 上 `FASTOPS_VERIFY=1` 會把每個用快取得到的 MEAN 結果再用 float 算一次比對；`run`、`fuzz 30`、`cmp 20` 都沒有不一致。

**B. 硬體：D-cache 寫回不等回應（posted write-back，CPU 微架構，`dcache_pro.v`）**

助教說可以改 CPU 微架構（含 cache）。AXI 介面和設定都沒動，bridge 也沒改。

- miss 或 `cbo.zero` 換掉 dirty line 時，把資料交給 bridge 後立刻開始讀新的 line，不等寫入回應。最多同時 4 筆寫入在路上（計數器 + 一個存 line 位址的 FIFO；回應依序回來）。
- 要讀的 line 如果還有寫入在路上，先等它完成。
- `cbo.clean` / `cbo.flush` / `cbo.inval` 和 fence.i 的整個 cache 寫回，要等所有寫入都收到回應才算完成。NPU 讀 DDR 之前一定先做 `cbo.clean`，所以 NPU 一定看得到 CPU 寫的資料；I-cache 也一樣。
- `dcache_pro.v` 的參數 `WB_POST` 設成 0 就回到原本的行為。

模擬結果（`SIM_WLAT=45`、`SIM_FILL`，5 筆都 PASS）：第 1 筆 8.93 → **7.28 × 10⁷**、第 2 筆 8.69 → **7.08 × 10⁷**（約 −18%）。照上面的校正，板子上預估約 7.4 × 10⁷（1.1～1.15 s）。

**一定要在板子上驗證**：`make prog` 看 timing（WNS、WHS ≥ 0），再 `make run` 確認 5/5 PASS。有問題就把 `WB_POST` 改成 0，或 `git checkout` 回 `dcache_pro.v`，再 `make prog`。

**試過但沒用：LayerNorm 的列去重。** `r·γ`、`m·g`、`β−b` 這三個 op 的 125 列裡其實只有幾種到幾十種不同的列，只算不同的列再複製回去，結果反而變慢（7.34 → 8.02 × 10⁷）。因為 element-wise 卡在把結果寫回 DDR，複製的寫入量跟原本一樣。B 做完之後寫入變便宜，可以再試一次。

### 12/16 凌晨：再加兩項純軟體（`npu_1215e_sw`）

板子上 `npu_1215d`（軟體包 + D-cache）實測：每筆 7.64～7.86 × 10⁷，5 筆 5951 ms，5/5 PASS，WNS +0.199 ns。模擬（`SIM_WLAT=45`）第 1 筆 7.28 × 10⁷。

| 修改 | 檔案 | 模擬第 1 筆 |
|---|---|---|
| 起點 | | 7.28 × 10⁷ |
| `pack_rows`：K = 125 的列沒有對齊 4 byte，memcpy 退回一次搬 1 byte；改成讀對齊的 word 再移位拼起來 | `npu_gemm.cc` | |
| TRANSPOSE 每次 64 byte 的對齊列：用 word 迴圈取代 memcpy 呼叫 | `fast_ops.h` | 7.11 × 10⁷ |
| BMM 的 RHS 轉置（V → Vᵀ）：4 × 4 byte 一塊，4 次 word 讀取 | `micro/kernels/batch_matmul.cc` | **7.05 × 10⁷（−3.2%）** |

都是搬資料的方式不同，bytes 完全一樣。host 上 `FASTOPS_VERIFY=1` 會把新的轉置和原本的逐一比對。

**LayerNorm 列去重在 D-cache 修改之後又試了一次，還是變慢**（7.28 → 7.64 × 10⁷）。少算的 VEC 時間（−4.3 × 10⁶）比不上把列複製回去的成本。element-wise 的瓶頸是「輸出寫多少」，不是「算多少」，這條路可以放棄。

### 接下來可以做的（照預估效益排序）

| 做法 | 預估 | 備註 |
|---|---|---|
| B 上板驗證 | −18% | 最優先 |
| B 之後重新跑 profile（`SIM_PROF`），看新的瓶頸 | | element-wise / GEMM 讀回的比例會變 |
| GEMM 加倍（256 MAC / 拍）、VEC 一拍 2 個元素 | 各約 5～10% | 要改 NPU；LUT 已用 70%，timing 要注意 |
| 非 A 層（第 1、4 層）的 TRANSPOSE 不複製 | 約 2% | 純軟體 |

### 板子操作的小抄

- `sw/project.mk` 不在 git 裡，要自己建（內容同助教給的預設：`bert_medium_int8.tflite`、`bert_stream_fe`、arena 8000000、`riscv64-unknown-elf`）。
- WSL 要先在 PowerShell `usbipd attach --wsl --busid <BUSID>` 接上板子。JTAG 抓不到（`no current hw_target`）時：`killall -9 vivado hw_server cs_server`，`lsusb` 查 Device 編號，`sudo chmod 666 /dev/bus/usb/001/00X`。
- RTL 沒改時 `make prog` 會跳過合成，只燒錄（約 1 分鐘）。板子斷過電就要重燒。
- 量各部分時間：`project.mk` 加 `APP_DEFINES += -DOP_PROFILE=1`，量完刪掉。
- 每次板子上 5/5 PASS 就 commit 一次。

以下是 12/15 白天的紀錄（RTL 模擬沒有 `SIM_WLAT`，數字比板子少約 20%）。


## 0. 這次更新（12/15）先看這裡

在 `2d52306` 之上做的事，數字都是 RTL 模擬（真實 CPU + NPU RTL，DDR latency 25～40）量的，5 筆測資都 PASS：

| 版本 | 1 筆 inference（cycles） |
|---|---|
| `2d52306`（原本） | 2.75 × 10⁸ |
| + SMX、LOAD_W / RUN 雙緩衝、NPU 算 MEAN、RESHAPE 不複製 | 約 1.75 × 10⁸ |
| + A、B：`bert_plan` 跳過算了也用不到的部分（見 §4.1） | 1.168 × 10⁸ |
| + D：NPU 每條 lane 一拍 8 個 MAC | 1.030 × 10⁸ |
| + MEAN 的 float 少做幾步、plan 只建一次、單列 BMM 直接算 | 9.85 × 10⁷ |
| + D-cache 支援 `cbo.zero`（改 CPU，見下方）；GEMV 改成算行總和；GEMM 讀回一次寫滿整條 cache line | 7.57 × 10⁷ |
| + V 的 TRANSPOSE 不搬資料，GEMV 直接用步距讀原本的位置 | **7.22 × 10⁷** |

同樣的模擬設定下，`2d52306` 板子上量到 3.19 × 10⁸（比模擬多約 16%）。照這個比例，新版在板子上約 8.4 × 10⁷（65 MHz 約 1.3 秒），是 `2d52306` 的 3.8 倍快。**板子上還沒量過，要先跑 Vivado。**

**這一輪改了 CPU 的 D-cache（`cbo.zero`）。** 助教在 Discord 說可以改 CPU 微架構（包含 cache），所以把原本有 decode 但沒接上的 `cbo.zero` 接到 `dcache_pro.v`：命中就把整條 line 清成 0、標 dirty；沒命中就先把 victim 寫回（如果 dirty），再直接放一條全 0 的 line，**不從 DDR 讀**。CPU 每次要寫滿一整條 output line 之前先下 `cbo.zero`，省掉 write-allocate 的讀取。改到的檔案：`dcache_pro.v`、`MEM.v`、`Backend_top.v`、`mmu.v`。軟體開關是 `npu_hw.h` 的 `NPU_CBO_ZERO`，設成 0 就不會發 `cbo.zero`。

**NPU 寫 DDR（WB）已經拿掉了。** 規定寫「涉及 AXI 的設定都不能改」，WB 會用到原本沒用的 AXI 寫入通道，有風險，所以硬體和軟體都刪掉，AW / W 回到原本的固定值。

**接手的人要做的事：**
1. `make prog`，看 timing（WNS、WHS 要 ≥ 0）和使用量。這版的硬體改動是 SMX、雙緩衝、8 MAC。Yosys 估 NPU：DSP 91 → 159（板子 240）、BRAM 約多 12 塊、LUT 約多 1900。
2. `make run`，5 筆都要 PASS。
3. 板子上結果錯：先把 `npu_hw.h` 的 `NPU_CBO_ZERO` 設成 0（不用 `cbo.zero`），再把 `bert_plan.h` 的 `NPU_BERT_PLAN` 設成 0（所有 op 照完整形狀算），確認是不是 plan 的問題；其他開關見 §4。
4. 時脈（E）：上面兩步都過了，再把 `sw/app/platform_config.h` 的 `PLATFORM_CLOCK_HZ` 改成 `70000000u`，`make prog` 看 WNS；過了再試 75 MHz。每次只升 5 MHz。

**A～E 各做了什麼：**

| | 做法 | 結果 |
|---|---|---|
| A | 6 層（0、2、3、5、6、7）的 attention scale MUL 不管輸入是多少，輸出都是 127。這時 Q、K、Q·Kᵀ 都不用算；softmax 每一列都一樣，P·V、out-proj 也都只算 1 列，殘差的 ADD 再 broadcast 回去 | 含在 1.168 × 10⁸ 裡 |
| B | 分類只用最後一層的第 0 個 token。最後一層的 K、V 照常算，其他（Q、attention 輸出、FFN、LayerNorm）只算第 0 列 | 同上 |
| C | **這個模型做不到。** mask 那條路的量化 zero point 是 127，`1 - mask` 對 padding 位置算出來是 +1，超出可表示的範圍，被壓成 127（= 0）。所以 int8 模型裡 mask 完全沒作用，padding token 也有參與 attention，跳過會改變結果。`bert_plan` 每次會用實際的 mask 值驗證，證明成立才會跳；這個模型永遠不成立，所以不會跳 | 不適用 |
| D | X_mem、W_mem 拆成偶數 word / 奇數 word 兩半（BRAM 數量幾乎不變），RUN 一拍讀一對 word，每條 lane 8 個乘法；加法樹多切一級，路徑不會比原本長 | RUN 時間減半，整體 −12% |
| E | 需要 Vivado 的 timing report 才能決定，雲端環境沒有 Vivado。用 Yosys 估 NPU 最長的邏輯路徑：改版前後都是 20 級，在 VEC 單元，D 沒有變長。所以先照上面第 4 步試 | 待上板 |

## 1. 目前成果

### 效能（板上實測，65 MHz）

| | 1 筆 inference | 5 筆合計 |
|---|---|---|
| 原始純軟體 | 5.26 × 10¹⁰ cycles（810 秒） | 約 67 分鐘 |
| **目前版本** | **3.19 × 10⁸ cycles（4.9 秒）** | **1.59 × 10⁹ cycles（24.5 秒）** |
| 加速倍數 | 約 165 倍 | |

正確性：公開測資 5/5 PASS。

### 和 baseline 比

baseline 是「SIMD MAC + AXI burst」，每個 cycle 最多做 4 個乘加。以 1 筆 inference 來算：

- FC + BMM 一共約 3.3 × 10⁹ 個乘加，所以 baseline 光矩陣乘法就**至少**要 8.3 × 10⁸ cycles。
- 其他運算（softmax、layernorm 等）baseline 也要跑，用原始軟體約 3.45 × 10⁹ cycles。
- 合計 baseline 每筆至少約 4.3 × 10⁹ cycles。我們是 3.19 × 10⁸，大約是它的 1/13。

### 硬體狀態

| 項目 | 數值 |
|---|---|
| Clock | 65 MHz |
| Timing | WNS +0.153 ns、WHS +0.017 ns（都是正的，符合規定） |
| LUT | 60.4% |
| BRAM | 61.9%（83.5 / 135） |

## 2. 優化過程

每一步都在板上量過（1 筆 inference）：

| commit | 做了什麼 | cycles | 比上一版快 |
|---|---|---|---|
| — | 原始純軟體 | 5.26 × 10¹⁰ | — |
| `64a106f` | NPU：16-lane INT8 GEMM，負責 FC、BMM | 4.02 × 10⁹ | 13.1× |
| `2a61298` | 非矩陣運算改寫成快速版本（結果逐位元一樣） | 1.44 × 10⁹ | 2.8× |
| `efca86c` | requant 改在 NPU 做；broadcast 運算改查表 | 6.70 × 10⁸ | 2.2× |
| `161ce5f` | NPU 加上 VEC 單元，負責 element-wise 運算 | 3.67 × 10⁸ | 1.8× |
| `835304c` | VEC 結果先放進 FIFO，CPU 不用等 | 3.35 × 10⁸ | 1.10× |
| `2d52306` | requant 結果也走 FIFO；BMM 的 row sum 改由 NPU 算 | 3.19 × 10⁸ | 1.05× |

12/15 的修改（RTL 模擬量的，DDR latency 25～40；同設定下 `2d52306` 是 2.75 × 10⁸）：

| 做了什麼 | cycles | 比上一版快 |
|---|---|---|
| SMX：softmax 的 max、Σexp、輸出換算都在 NPU 做（CPU 只算每列的倒數） | — | softmax 5.0 × 10⁷ → 4.8 × 10⁶ |
| LOAD_W、RUN 不用等做完：W、C 各兩個 bank，算 tile t+1 的同時 CPU 讀 tile t | 1.90 × 10⁸ | 1.45×（兩項合計） |
| MEAN 的列總和用 RUN（W 全 1）算；int8 RESHAPE 不複製，下一個 op 直接讀來源 | 1.75 × 10⁸ | 1.09× |
| A、B：`bert_plan` 跳過結果到不了輸出的運算（§4.1） | 1.168 × 10⁸ | 1.50× |
| D：每條 lane 一拍 8 個 MAC（共 128 MAC / 拍） | 1.030 × 10⁸ | 1.13× |
| MEAN 的 float 少做除法和 fmin / fmax；plan 只建一次；單列的 BMM（P·V）不轉置 V、直接算 | **9.85 × 10⁷** | 1.05× |

（WB 版本曾經做到 1.47 × 10⁸，但因為會用到 AXI 寫入通道，已經拿掉。）

## 3. 硬體（`Platform/hw/srcs/NPU.v`）

AXI interface 沒有改。NPU 只從 DDR **讀**資料，不寫回；結果都由 CPU 讀回再存進記憶體，所以不用處理寫回時的 cache coherence。

| 單元 | 做什麼 | 重點 |
|---|---|---|
| GEMM | `C[m][n] = Σ_k W[n][k] · X[m][k]` | 16 lane，每 lane 每 cycle 做 8 個 MAC（共 128 MAC/cycle）。X 32K word、W 每 lane 2 bank × 512 word，都拆成偶數 / 奇數 word 兩半，一拍讀一對；所以 RUN 的 Kw 必須是偶數（driver 把 K 補到 8 的倍數） |
| ones row | 多算一列 `Σ_k W[n][k]` | 用來修正 input 的 zero point |
| ones weight（RUN `rs1[17]`） | 把 W 全當成 1，算出 `Σ_k X[m][k]` | 用來修正 BMM 另一邊的 zero point |
| requant（QSTART） | `MultiplyByQuantizedMultiplier` + offset + clamp | 和 TFLM 的 gemmlowp 寫法逐位元相同；每 4 個 int8 打包成一個 word 放進 FIFO |
| VEC | ADD、SUB、MUL、SQUARED_DIFFERENCE | 第 e 個元素讀 `a[(e/Ha)%Pa]` 和 `b[(e/Hb)%Pb]`，本模型所有 broadcast 形狀都能表示；兩張 256 格的表 + requant；每 cycle 處理 1 個元素 |
| FIFO | 16 個 word，QSTART 和 VEC 共用 | 水位依實際延遲設定（QSTART < 10、VEC < 12），避免溢位 |

**NPU 指令（funct3）**：0 SMX、1 LOAD_X（`rs2[31]=1` 時改載入 B_mem）、2 LOAD_W、3 RUN、4 READ_C、5 QSTART、6 SET（參數和查表）、7 VEC（START / READ / STOP）

12/15 新增的硬體（細節都寫在 `NPU.v` 開頭的註解）：

| 單元 | 做什麼 | 重點 |
|---|---|---|
| 非同步 LOAD_W / RUN | loader、RUN 各有自己的狀態機；W_mem 2 bank × 512 word、C_mem 2 bank × 256 列 | LOAD_W `rs2[24]`、RUN `rs1[18]`/`rs1[19]`、READ_C / QSTART `rs1[9]` 選 bank |
| 指令互鎖 | 用到忙碌中資源的指令先不收（`cmd_pend`），CPU 照樣停在 EX 等 | 所以只用 bank 0 的舊寫法結果完全一樣 |
| SMX | 每列：找 max → Σ accT[max−x]（pass A，背景跑）；CPU 讀 sum、算倒數寫回；pass B 每拍輸出一個元素 | 表格由 CPU 用 TFLM 原公式算；和 `SoftmaxInt8Fast` 逐位元相同 |
| 8 MAC / lane | X_lo / X_hi、W_lo / W_hi；乘完先兩組各加 4 個，再累加（多一級管線） | VEC、SMX 一拍只用一個 word：讀兩半，用位址最低位選 |

## 4. 軟體

| 檔案 | 內容 |
|---|---|
| `Platform/sw/project/npu_gemm.cc` | FC 和 BMM 共用的 GEMM driver：tiling、cache clean、zero point 修正、讀回結果 |
| `Platform/sw/project/fast_ops.h` | element-wise 運算：資料夠多就交給 VEC，不然用 CPU 版（一樣逐位元正確） |
| `Platform/sw/project/npu_hw.h` | NPU 指令、cache clean、memory barrier；功能開關 |
| `Platform/sw/project/bert_plan.cc`、`.h`（12/15 新增） | 跳過結果到不了輸出的運算（A、B，C 有驗證但這個模型不成立），見 §4.1 |

**功能開關**（`npu_hw.h`，預設都是 1；設成 0 就退回原本的寫法，板子上出錯時用來找問題）：

| 開關 | 關掉之後 |
|---|---|
| `NPU_BERT_PLAN`（`bert_plan.h`） | 所有 op 照完整形狀算 |
| `NPU_LAZY_RESHAPE` | RESHAPE 照常複製 |
| `NPU_HW_MEAN` | MEAN 的列總和改回 CPU 算 |

softmax 走 SMX、GEMM 走雙緩衝沒有開關（它們不碰 cache 一致性，風險低）。

`tflm_patches/` 裡改過的 TFLM 檔案：

| 檔案 | 改了什麼 |
|---|---|
| `reference/fully_connected.h`、`reference/integer_ops/fully_connected.h` | int8 FC 改走 NPU（這版 TFLM 的 int8 FC 實際寫在 `integer_ops` 裡） |
| `reference/batch_matmul.h` | int8 BMM 改走 NPU |
| `reference/integer_ops/add.h`、`mul.h`，`reference/sub.h`，`micro/kernels/squared_difference.cc` | 改呼叫 `fast_ops` |
| `reference/reduce.h` | MEAN：連續加總一整列 |
| `reference/transpose.h` | TRANSPOSE：一次搬一整列 |
| `reference/softmax.h` | exp 改查表；遇到相同的差值就沿用前一個結果；12/15 起改走 SMX |
| `micro/kernels/batch_matmul.cc` | 12/15：LHS 只有 1 列（A、B 之後的 P·V）時直接算，不轉置 V |
| `reference/reduce.h` 的 MEAN 收尾 | 12/15：除以 2 的次方改成乘它的倒數（完全相等）、clamp 不經過 fmin / fmax。已窮舉 575 萬個輸入和原本逐位元比對 |
| `micro/kernels/squared_difference.cc` | 12/15：要不要 broadcast 改成 Eval 時依形狀判斷（`bert_plan` 會換形狀） |
| `micro/kernels/reshape.cc`（12/15 新增） | int8 RESHAPE 只記下「來源 → 目的」，不複製；下一個 op（這個模型一定是 TRANSPOSE 或 FC）直接讀來源。其他 patched kernel 一開始會呼叫 `LazyFlush()` 補做複製，所以順序不同也不會錯 |

### 4.1 `bert_plan`：跳過結果到不了輸出的運算

做法（細節寫在 `bert_plan.h` 開頭）：

- 第一次跑的時候讀模型的 graph，找出 8 個 attention block（BMM → MUL → ADD(mask) → ADD → SOFTMAX → BMM）。
- 每次 inference，在 mask 算好之後、第一個逐列運算之前，從輸出往回推每個張量真正需要幾列（B 從 STRIDED_SLICE 推出最後一層只要第 0 列），再往前推哪些軸的值全部一樣（A）。
- 只要一個 op 的輸出用不到就整個跳過；要算的 op 在 Eval 期間把 eval tensor 的 `dims` 換成縮小後的形狀，資料連續存放。這個模型的所有 kernel 都在 Eval 時才讀形狀，所以 kernel 不用改。
- hook 在 `tflm_ops.cc` 裡：註冊完 op 之後把 11 種 op 的 `invoke` 換成包一層的版本。**沒有改 TFLM 的核心檔案。**
- 規劃失敗（例如形狀對不上）會自動退回：先關 A，再關 C，最後整個不用，照完整形狀算。

為什麼一定正確：
- A：MUL 對 256 個可能的輸入算一遍，輸出都一樣才成立，只看量化參數。
- B：只是不算沒人用的列。
- C：用實際的 mask 值，證明 padding 的 key 在 softmax 一定是 0、而且不加進分母，才會跳。

驗證：`./bert_host cmp N` 用隨機輸入（各種長度、亂的 mask、部分功能關掉）各跑一次「plan」和「完整計算」，比對 int8 輸出。目前 140 筆都一樣；5 筆公開測資在 host 和 RTL 模擬都 PASS。

**為什麼結果會逐位元一樣：**
- 這版 TFLM 沒定義 `TFLITE_SINGLE_ROUNDING`，所以 requant 都照 gemmlowp 的兩次 rounding 寫。
- 所有查表都在板子上用原本的公式現場算出來，不在電腦上先算好。
- zero point 修正用的是精確的整數恆等式：`Σ(w+zw)(x+zx) = Σwx + zx·Σw + zw·Σx + K·zw·zx`。

## 5. 怎麼驗證

| 層級 | 工具 | 測什麼 |
|---|---|---|
| NPU 單元 | `host_sim/tb/tb_npu.v`（iverilog） | 隨機 GEMM、requant、VEC 的 4 種運算和各種 broadcast；也測 CPU 讀很慢、FIFO 塞滿的情況 |
| 軟體 | `host_sim/`（電腦上跑完整 BERT，約 2 秒 / 筆） | `FASTOPS_VERIFY=1` 時，每次呼叫都同時跑 TFLM 原本的寫法，逐位元比對；`./bert_host fuzz N` 用隨機輸入測 |
| 整個系統 | `host_sim/rtl_sim/`（Verilator） | 用真實的 CPU + NPU RTL 跑板子用的 `main.bin`，DDR 和 UART 用模型代替；有 sampling profiler（`SIM_PROF`） |
| 板子 | `make prog && make run` | 最後確認 |

上板子之前，前三層都要先過。

## 6. 時間花在哪裡

最新版（RTL 模擬，第 1 筆，7.34 × 10⁷）：

| 部分 | cycles | 佔比 | 說明 |
|---|---|---|---|
| NPU GEMM（FC + BMM） | 2.68 × 10⁷ | 37% | 其中約 1.0 × 10⁷ 是 CPU 在等 NPU 做完 RUN（算力不夠），其餘是讀回 requant 結果 |
| element-wise（VEC：LayerNorm、殘差） | 2.15 × 10⁷ | 29% | VEC 一拍一個元素，CPU 一次讀 4 個；兩邊速度差不多 |
| memcpy | 0.74 × 10⁷ | 10% | 第 1、4 層（沒有 A）的 Q / K / V / 輸出 TRANSPOSE、BMM pack |
| GEMV（A 層的 P·V） | 0.36 × 10⁷ | 5% | 行總和，讀 V 的 cache miss 為主 |
| soft-float（MEAN 收尾、QUANTIZE 等） | 約 0.3 × 10⁷ | 4% | |
| MEAN | 0.21 × 10⁷ | 3% | |
| BMM 的 TransposeRowsColumns（第 1、4 層） | 0.15 × 10⁷ | 2% | |
| `bert_plan` | 0.1 × 10⁷ | 1% | 只有第 1 筆，之後 plan 沿用 |

以下是 `161ce5f` 那版的舊資料：

下表是 `161ce5f` 那版在 RTL 模擬裡量的（DDR latency 設 25～40 cycles，1 筆共 3.17 × 10⁸）。之後兩個 commit 又改善了 FIFO 讀回和 row sum，最新版還沒重新量。

| 部分 | cycles | 佔比 |
|---|---|---|
| NPU GEMM（FC + BMM） | 1.22 × 10⁸ | 39% |
| 　其中 RUN（真正在算） | 5.2 × 10⁷ | |
| 　其中讀回 requant 結果 | 約 3.0 × 10⁷ | 之後已改成 FIFO |
| 　其中 LOAD_W | 約 1.0 × 10⁷ | |
| 　其中其他（cache clean、BMM row sum 等） | 約 3.0 × 10⁷ | row sum 之後已改由 NPU 算 |
| VEC element-wise | 8.0 × 10⁷ | 25%（之後已改成 FIFO） |
| SOFTMAX | 4.3 × 10⁷ | 13% |
| memcpy（主要是 RESHAPE） | 3.2 × 10⁷ | 10% |
| MEAN | 1.6 × 10⁷ | 5% |

## 7. 要注意的地方

1. **不要用有 vtable 的全域物件或 TFLM profiler 物件。** linker script 沒有保留 `.init_array`，全域物件的 constructor 不會執行。就算改成第一次用到才建立 profiler 物件，板子也連續 5 次卡住（RTL 模擬卻正常），原因沒找到。要量時間，就在函式開頭和結尾直接讀 `mcycle`。
2. **X_mem 不要加大到 64K word。** BRAM 太分散，CPU 裡的一條路徑 timing 會過不了。另外 X_mem 的讀取位址一定要直接來自一個 register；如果經過 mux，Vivado 會報 DRC REQP-1962。
3. **板子斷電或 USB 重插之後，要先 `make prog`。** 建議用 `usbipd attach --wsl --busid 2-3 --auto-attach`，斷線時會自動重連。
4. **板子上浮點數有時候會印錯**，例如 `33Output[0]: Actual=0.0`，RTL 模擬裡卻正常。最新版印得正常，PASS/FAIL 判斷也不受影響，原因沒找到。
5. **`Platform/sw/project.mk` 沒有進 git。** 它指定模型名稱和 `TENSOR_ARENA_SIZE := 8000000`。從乾淨的 clone 測試過：有這個檔案才能正確 build。要不要 `git add -f` 加進去，或是寫進 README，需要大家決定。
6. **板子在跑的時候，不要改 `Platform/` 底下的檔案。** `make run` 會重新編譯，可能把改到一半的檔案編進去。
7. **RUN 的 Kw 必須是偶數**（一拍一對 word）。`npu_gemm.cc` 把 K 補到 8 的倍數，`fast_ops.h` 的 NPU MEAN 只收 8 的倍數；新增 RUN 的呼叫要遵守。`host_npu.cc` 遇到奇數會直接報錯。
8. **`bert_plan` 靠「kernel 在 Eval 時才讀 eval tensor 的 dims」**。如果之後改的 kernel 在 Prepare 先算好形狀存起來（像原本 SQUARED_DIFFERENCE 的 `requires_broadcast`），在縮小的形狀下會算錯。改完一定要跑 `./bert_host cmp 40`。
9. **`cbo.zero` 只能用在「整條 line 之後會被完整寫滿」的地方**（它會把整條 line 清成 0）。目前用在：VEC / SMX 讀回（`fifo_to_words`）、GEMM 讀回（兩個 tile 湊成一條 line 才寫，見 `npu_gemm.cc` 的 `half_buf`）、TRANSPOSE 的整列複製、`pack_rows`。新增使用的地方要確認 line 完全落在輸出範圍內。
10. **延遲的 TRANSPOSE（`fastops::LazyTr`）**：只有在 `bert_plan` 確認「下一個 op 就是單列的 BMM，而且只有它讀」時才不搬資料。其他任何 kernel 遇到還沒搬的資料，都會先呼叫 `LazyFlush()` 補做（輸出和來源重疊時會先複製到暫存區）。

## 8. 還可以做的優化（照預估效益排序）

| 做法 | 預估省下 | 說明 |
|---|---|---|
| 拉高時脈（E） | 時間 −7%（70 MHz）～ −13%（75 MHz） | 見 §0 第 4 步；要上板跑 Vivado |
| GEMM 再加倍到 256 MAC / 拍（一個 DSP 算兩個 int8 乘法，或 32 lane） | 約 0.8～1.0 × 10⁷ | CPU 現在約 1.0 × 10⁷ 在等 RUN；BRAM 多約 16 塊，timing 較緊 |
| VEC 一拍 2 個元素，VEC READ 一次回 2 個 word | 約 0.5～0.8 × 10⁷ | element-wise 現在 NPU 和 CPU 兩邊都快滿了，要一起加速 |
| 第 1、4 層的 Q / K TRANSPOSE 也延遲：NPU 的 LOAD_X 支援「每列 16 word、列距 512 byte」 | 約 0.2～0.3 × 10⁷ | 要改 NPU loader |

## 9. 常用指令

```bash
# 板上執行
cd Platform && make prog && make run          # 看到 Listening 按 CPU Reset，選單打 t

# 電腦上驗證（約 3 秒 / 筆）
cd host_sim && make src && make && ./bert_host run && ./bert_host fuzz 20
# plan 和完整計算比對（隨機輸入，int8 輸出要一模一樣）
./bert_host cmp 40

# NPU 單元測試
cd host_sim/tb && iverilog -g2012 -o t.vvp tb_npu.v ../../Platform/hw/srcs/NPU.v && vvp -n t.vvp

# 整個系統的 RTL 模擬（約 0.9M cycles / 秒）；DDR latency 設 25～40 和板子最接近
cd host_sim/rtl_sim && SIM_LAT_MIN=25 SIM_LAT_MAX=40 SIM_UART_CYCLES=0 make run BIN=../../Platform/build/sw/main.bin CYCLES=450000000
```

## 10. 交件前要做的事

- README.md 要補上：改了哪些 TFLM 檔案（都放在 `tflm_patches`）、NPU 架構、host_sim 工具怎麼用。
- 截止時間是 2026-12-24 10:00，以 `main` 最後一個 commit 的時間為準。
- 截止後一定要把 repo 改成 public，否則 0 分。
