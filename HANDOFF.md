# BERT-Medium NPU 交接文件

更新日期：2026-12-17　最新版本在本地分支 `ln-fuse`（`c8073b6`，板上 5 筆合計 3031 ms，尚未 push）。§1～§10 主要是 12/14（`2d52306`）的紀錄，12/15～12/16 在 §11，12/17 在 §12～§16。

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
| ~~第 1、4 層的 Q / K TRANSPOSE 也延遲~~（12/17 已用純軟體做掉，見第 13 節） | — | — |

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

---

## 11. 12/14～12/16 的工作（timidtimmm）

### 11.1 成果

每筆 inference 從 4.9 秒降到約 1.07 秒，快約 4.6 倍。下表每一行都是板子上實測（65 MHz），5 筆公開測資都 PASS：

| commit | 這一步做了什麼 | 每筆 cycles | 5 筆合計 |
|---|---|---|---|
| `2d52306` | 12/14 的版本（§1～§10） | 3.19 × 10⁸ | 約 24.5 s |
| `5779d81` | NPU 加 SMX、雙緩衝、每 lane 8 MAC；`bert_plan` 跳過計算；D-cache 加 `cbo.zero`；修 `linker.ld` | 9.07 × 10⁷ | 7008 ms |
| `d4d2b43` | D-cache 寫回不等 DDR 回應；MEAN、RSQRT 不重算 | 7.64～7.86 × 10⁷ | 5951 ms |
| `bb611a3` | 搬資料改用 word；planner 移到 Prepare | 7.43～7.61 × 10⁷ | 5764 ms |
| **`ded87f2`** | **GEMM 一拍兩列，乘法改用 DSP** | **6.92～7.09 × 10⁷** | **5367 ms** |

最終的 timing：WNS +0.071 ns、WHS +0.017 ns。NPU 資源：LUT 7,823（其中 LUTRAM 374）、FF 5,670、RAMB36 50、RAMB18 52、DSP 159。

### 11.2 NPU（`Platform/hw/srcs/NPU.v`）

AXI 介面沒有改，NPU 仍然只讀 DDR、不寫 DDR。細節寫在 `NPU.v` 開頭的註解。

| 單元 | 做什麼 | 重點 |
|---|---|---|
| SMX（funct3 = 0） | softmax：每列找 max → Σ exp（背景跑）→ CPU 算倒數寫回 → 每拍輸出一個元素 | 表格由 CPU 用 TFLM 原公式算，和 `SoftmaxInt8Fast` 逐位元相同 |
| 非同步 LOAD_W / RUN | loader、RUN 各有狀態機；W_mem 2 bank × 512 word、C_mem 2 bank × 256 列 | 算 tile t+1 的同時，CPU 讀 tile t 的結果。LOAD_W `rs2[24]`、RUN `rs1[18]`/`rs1[19]`、READ_C / QSTART `rs1[9]` 選 bank |
| 指令互鎖 | 用到忙碌中資源的指令先不收（`cmd_pend`），CPU 停在 EX 等 | 只用 bank 0 的舊寫法結果完全一樣 |
| GEMM 一拍兩列 | 第 m 列從 X_mem 的 B port 讀，第 m+1 列從 A port 讀；兩列共用同一對 W word | X、W 的 BRAM 數量和讀取量都不變；每拍 256 MAC |
| DSP 乘法 | 兩列同一個 k 的 X 打包成 `xa·2^16 + xb`，一個 DSP48E1 同時算兩個 int8 乘法；每 lane 8 個 DSP，兩兩用 PCIN 串接，第 1 個加常數 BETA = 32640 | 所有 int8 組合都精確。原本 128 個 LUT 乘法器全部拿掉，NPU 的 LUT 從 16,157 降到 7,823 |
| C_mem 寫入 | a 列第 10 拍寫，b 列第 11 拍寫；只有一個寫入敘述，位址 / 資料先存一拍 | **一定要維持單一寫入敘述**，否則推不成 BRAM（見 11.7） |

### 11.3 CPU（`Platform/hw/srcs/sources_1/imports/`）

助教在 Discord 確認可以改 CPU 微架構（含 cache）。AXI 介面、設定和 bridge 都沒有改。

- **`cbo.zero`**（`dcache_pro.v`、`MEM.v`、`Backend_top.v`、`mmu.v`）：原本有 decode 但沒接上。命中就把整條 line 清 0 並標 dirty；沒命中就把 victim 寫回後直接放一條全 0 的 line，不從 DDR 讀。CPU 要寫滿一整條輸出 line 之前先下 `cbo.zero`，省掉 write-allocate 的讀取。
- **寫回不等回應（posted write-back，`dcache_pro.v`）**：換掉 dirty line 時，資料交給 bridge 後立刻開始讀新的 line，不等 DDR 的 B 回應；最多 4 筆寫入在途（計數器加位址 FIFO）。要讀的 line 若還有寫入在途就先等它。`cbo.clean`、`cbo.flush`、`cbo.inval` 和 fence.i 會等全部寫入完成，所以 NPU 和 I-cache 一定讀得到 CPU 寫的資料。原本每寫回一條 line 都要等 DDR 回應，這項約省 18%。

### 11.4 軟體

**`bert_plan`：跳過結果到不了輸出的計算**（`Platform/sw/project/bert_plan.cc`、`.h`）

- 讀模型的 graph，從輸出往回推每個 tensor 真正需要幾列、哪些軸的值都一樣。用不到的 op 整個跳過；要算的 op 在 Eval 期間把 eval tensor 的 `dims` 換成縮小的形狀。
- hook 在 `tflm_ops.cc`：註冊完 op 後把 11 種 op 的 `invoke`（和 `prepare`）換成包一層的版本，沒有改 TFLM 核心檔案。
- **A**：6 層（0、2、3、5、6、7）的 attention scale MUL 對 256 個可能的輸入都輸出 127，只看量化參數。這時 Q、K、Q·Kᵀ 不用算；softmax 每列都一樣，P·V 和輸出投影只算 1 列，殘差 ADD 再廣播回去。
- **B**：分類只用最後一層第 0 個 token（`[CLS]`）。最後一層的 K、V 照算，其餘只算第 0 列。助教 12/3 已確認可以。
- **C（不成立）**：這個 int8 模型的 mask 完全沒作用（`1 − mask` 對 padding 算出 +1，超出範圍被壓成 0），padding token 也參與 attention，所以不能跳。`bert_plan` 每次都用實際的 mask 驗證，這個模型永遠不會跳。
- **分析移到 Prepare**：`tflm_runner.cc` 只在 `Invoke()` 前後讀 `mcycle`，`AllocateTensors()`（所有 op 的 Prepare）不計時，而且整個程式只跑一次。所以模型分析和常見情況的計畫都在 Prepare 建好，推論時直接沿用。
- 規劃失敗會自動退回完整形狀，結果仍然正確。

**其他軟體修改**（結果都和 TFLM 原本的寫法逐位元相同）：

| 修改 | 檔案 |
|---|---|
| int8 RESHAPE 不複製，下一個 op 直接讀來源；只有下一個 op 是單列 BMM 時，TRANSPOSE 也不複製 | `tflm_patches/.../micro/kernels/reshape.cc`、`fast_ops.h` |
| MEAN 的列總和用 NPU 算（RUN，W 全 1） | `fast_ops.h`、`reference/reduce.h` |
| MEAN 的 float 收尾：輸出是總和的單調函數，記下每個輸出值看過的最小、最大總和，落在中間就直接用（快取跨測資保留） | `reference/reduce.h`、`fast_ops.h` 的 `MeanCache` |
| RSQRT：同一次呼叫裡相同的輸入值只算一次 | `tflm_patches/.../micro/kernels/elementwise.cc`（新增） |
| 單列的 BMM（A、B 之後的 P·V）直接算行總和，不轉置 V | `micro/kernels/batch_matmul.cc` |
| 搬資料：`pack_rows` 未對齊的列改讀 word 再拼接；TRANSPOSE 的短列用 word 迴圈；V 的轉置改成 4 × 4 byte 區塊 | `npu_gemm.cc`、`fast_ops.h`、`batch_matmul.cc` |
| GEMM 讀回兩個 tile 湊成一條 cache line 才寫（配合 `cbo.zero`） | `npu_gemm.cc` |

**`linker.ld` 的修正**（`Platform/sw/runtime/linker.ld`）：原本只把 `.bss` 清 0，沒收 `.sbss`（8 byte 以下的全域變數）。`bert_plan` 的旗標因此開機時是亂的，planner 在板子上沒啟動（NPU 呼叫 178 次，正常是 70 次），速度慢將近一倍，結果卻還是對的。加上 `*(.sbss .sbss.* .scommon)` 和 `*(.sdata .sdata.*)` 後修好；memory map 沒有改。

### 11.5 驗證方法

- **板子**：`make prog` 後確認 WNS、WHS ≥ 0，`make run` 確認 5/5 PASS。這是唯一算數的結果。
- **host**（`host_sim`，`VERIFY=1`）：每個快速 kernel 都和 TFLM 原寫法比對；新的轉置和 MEAN 快取也會逐一比對。`./bert_host cmp 40` 比對 plan 和完整計算。
- **NPU 單元測試**（`host_sim/tb/tb_npu.v`）：新增 DSP 打包的極端值測資（全 −128、±127、X 全 127 配 W 全 −128 等），ALL PASS。
- **RTL 全系統模擬**：`sim_main.cpp` 新增兩個選項，加上後和板子差約 1～10%：
  - `SIM_FILL=<seed>`：開機時 DDR 是隨機值，抓「以為記憶體是 0」的 bug（`.sbss` 就是因為模擬的記憶體全是 0 才漏掉）。
  - `SIM_WLAT=<cycles>`：DDR 寫入回應延遲，寫入的資料要等回應才真的寫進記憶體。不加會少算約 20%。

```bash
cd host_sim/rtl_sim
SIM_FILL=5 SIM_WLAT=45 SIM_LAT_MIN=25 SIM_LAT_MAX=40 SIM_UART_CYCLES=0 \
  make run BIN=../../Platform/build/sw/main.bin CYCLES=600000000
```

模擬容易高估硬體加速的效果：GEMM 用 DSP 那次，模擬預估快 10%，板子上是 6.7%。

### 11.6 開關（設成 0 就退回原本的寫法）

| 開關 | 檔案 | 關掉之後 |
|---|---|---|
| `NPU_BERT_PLAN` | `bert_plan.h` | 所有 op 照完整形狀算 |
| `NPU_PLAN_IN_PREPARE` | `bert_plan.h` | 計畫改回第一筆推論時才建 |
| `NPU_CBO_ZERO` | `npu_hw.h` | 軟體不發 `cbo.zero` |
| `WB_POST` | `dcache_pro.v`（參數，要重新合成） | D-cache 每次寫回都等 DDR 回應 |

### 11.7 試過但沒用的，以及要注意的地方

| 方向 | 結果 |
|---|---|
| NPU 直接寫回 DDR（WB） | 會用到原本沒用的 AXI 寫入通道，可能違反「AXI 設定不能改」，已經拿掉 |
| LayerNorm 相同的列只算一次再複製 | 試兩次都變慢。element-wise 卡在「寫出多少資料」，複製的寫入量跟原本一樣 |
| 拉高時脈到 70 MHz | 不可行。週期要少 1.1 ns，但系統時脈的 slack 只剩 0.071 ns |
| VEC 一拍算 2 個元素 | 沒做。CPU 讀回結果每拍大約只收得到 1 個元素，效果有限 |

- **timing 幾乎沒有餘裕，建議不要再改 RTL。** 每次改都要重跑 `make prog`（約 40 分鐘）並確認 WNS、WHS ≥ 0。
- **GEMM 用 DSP 的第一版 timing 沒過**（WNS −0.665 ns）。原因是 C_mem 寫成兩個寫入敘述，Vivado 推不成 BRAM，16 條 lane 的 C_mem 全變成 distributed RAM（LUTRAM 1.1 萬個），佈局太擠，CPU 的 stall 路徑跟著超時。教訓：timing 不過時，最慢的路徑常常不在你改的地方，要先比對資源報告（LUTRAM、BRAM 有沒有突然變化）。
- **不需要 reset 的暫存器不要接 async reset**，可以減輕 reset 線的負載（第一版也有一條 reset recovery 超時）。

### 11.8 還沒做的事

- 問助教：D-cache 寫回不等回應算不算 CPU 微架構修改（AXI 介面和設定都沒改，只是同時會有多筆寫入在途）。
- 從 GitHub 重新 clone，照助教流程跑一次 `make prog && make run`。`Platform/sw/project.mk` 不在 git 裡，要先照助教的預設內容建好。
- README：範本的 `## Additional Comment` 要寫 Prepare 階段的處理、A / B 的保證、範本以外改過的檔案（`linker.ld`、D-cache）。（已完成；MEAN 門檻後來改在 Prepare 建好，不再跨測資保留任何資料，見 §15。）
- 投影片（分工表、架構、優化、準確率、延遲、資源用量）。
- 12/24 10:00 截止，以 main 最後一個 commit 為準；截止後 repo 一定要改成公開。

### 11.9 給接手者的建議
 
**如果還想加速**（先重新 profile 再挑：GEMM 改用 DSP 之後，瓶頸已經換了位置）
 
| 方向 | 預估 | 風險 | 說明 |
|---|---|---|---|
| 重新 profile | | 無 | 板子上開 `OP_PROFILE`，模擬裡用 `SIM_PROF`（加 `SIM_FILL`、`SIM_WLAT=45`），看現在時間花在哪 |
| FFN 融合：FC1 → GELU → FC2 以 tile 為單位一路算完，中間結果不寫回 DDR | 約 3～5% | 中（純軟體但改動大） | 助教 12/7 說跨 op 融合「只要做得到就可以」。element-wise 和 GEMM 讀回都卡在寫 DDR，少寫一次 125 × 2048 的中間結果就有幫助 |
| 第 1、4 層（沒有 A）的 Q / K TRANSPOSE 不複製 | 約 2% | 中 | TRANSPOSE 和 BMM 之間還有別的 op，來源可能被覆蓋，要確認記憶體規劃 |
| GEMM 讀回（QSTART FIFO）加快 | 待 profile | 中高（可能要改 NPU） | GEMM 算力加倍後，瓶頸應該變成 CPU 讀回 requant 結果 |
| 任何要改 RTL 的項目 | | 高 | slack 只剩 0.071 ns，改完很可能 timing 不過；每試一次 40 分鐘 |
---

## 12. 12/17 夜間的優化（overnight 分支）

完整的過程（每一步的量測、失敗的嘗試和原因）在 repo 外的 `Final_project/optimization_log.md`。

### 12.1 結果

| 版本 | RTL 模擬第 1 筆 | 板上 5 筆合計 |
|---|---|---|
| `d98539a`（main） | — | 5364 ms |
| + S1（`fence.i` 清 cache）+ G1（GEMV 一次掃所有 head）+ R1/R2（D-cache 8 筆在途、fence.i posted） | 58.37 M | 4797 ms |
| + V1（VEC 邊載入邊開始） | 57.18 M | 4705 ms |
| + G2（V 的 FC 讀回時算行總和） | 55.88 M | 4579 ms |
| + T1（ADD/SUB/SQDIFF 查表快取） | 55.18 M | 4502 ms |
| + T2（softmax exp 表快取） | 55.19 M（第 2 筆 54.10 M） | **4498 ms** |

### 12.2 找到的瓶頸

- element-wise 和 GEMM 讀回都受 **CPU 寫回 DDR 的吞吐量**限制：複製 64 KB 約 145 K cycles（約 60～70 cycles / line），跟 VEC 跑一個 pass 差不多。原因是 D-cache posted write 最多 4 筆在途，加上 `fence.i` / `cbo.clean` 的寫回是一條一條等回應。R1/R2 改善後，element-wise 改成受 VEC 每拍 1 個元素限制。
- 因此「只算不重複的列再複製」（LayerNorm 的列去重）沒有用：複製的成本跟重算差不多。patch 留在 `Final_project/attempts/L2_row_dedup.patch`。
- 時脈：timing 報告裡最差的路徑是 reset 的 recovery 路徑（`cpu_psr` 到 CPU 暫存器的 async CLR）；排除 reset 後，最差的資料路徑是 D-cache hit → pipeline stall → 前端指令佇列（+0.256 ns @65 MHz）。到 70 MHz 會失敗的路徑還包括 D-cache 內部和暫存器檔 → forwarding，要重切 CPU pipeline 才行。

### 12.3 修改的檔案

| 項目 | 檔案 | 開關 |
|---|---|---|
| S1 | `npu_hw.h` `clean_range` | `NPU_CLEAN_ALL_MIN`（0 = 關） |
| R1/R2 | `dcache_pro.v` | `WB_POST`（0 = 舊行為） |
| V1 | `NPU.v`（LOAD_X `rs2[30]`、VEC START 條件、`v_go`）、`fast_ops.h` `Vec()` | `NPU_VEC_STREAM` |
| G1 | `micro/kernels/batch_matmul.cc` `GemvRowInt8` | — |
| G2 | `npu_gemm.cc`、`npu_gemm.h`、`batch_matmul.cc`、`bert_plan.cc`（`OutputIsGemvRhsVia`、`CurrentOp`） | `NPU_GEMM_COLSUM` |
| T1 | `fast_ops.h` `ScaledTablesFor` | `NPU_SCALED_CACHE` |
| T2 | `reference/softmax.h` `SoftmaxInt8Fast` | — |
| F1（12/17 白天） | `bert_plan.cc` `FcWritesTransposed`、`npu_gemm.cc` | `NPU_FC_TRANSPOSE` |
| R1 列總和（12/17 白天） | `NPU.v`（VEC 第 10 級、`rsum_mem`、`SET 0x5005`、`VEC rs1=3`）、`fast_ops.h` `VecRowSums` / `SumLastAxis` | `NPU_VEC_ROWSUM` |
| LayerNorm 融合（12/17） | `NPU.v`（VEC 種類 4、keep / no-FIFO 模式、`npu_rq`）、`fast_ops.h` `Vec` / `LnTail`、`bert_plan.cc` `LnStart` / `LnStep` | `NPU_LN_FUSE` |
| F2（12/17 白天） | `bert_plan.cc` `BmmWritesTransposed`、`npu_gemm.cc`、`micro/kernels/reshape.cc`（延遲複製往下接） | `NPU_BMM_TRANSPOSE` |
| per-op profiling | `bert_plan.cc` `Wrapped<K>`、`op_profiler.cc` | `OP_PROFILE`（預設關；要印出還需要在 `tflm_runner.cc` 呼叫 `op_profiler_print`，不要提交那個改動） |

注意：`project.mk` 的 `APP_DEFINES` 只傳給 app 的原始碼，**不會傳給 TFLM kernel**（`fast_ops.h` 在 kernel 裡被編譯），要關掉 kernel 裡的功能請直接改原始碼的預設值。

### 12.4 板子

- 按 CPU Reset 之後再跑「不一樣的程式」有機會卡在 `AllocateTensors()`；先 `make prog`（RTL 沒變時只燒 bitstream，約 1 分鐘）再 `make run` 就正常。助教的流程是 `make prog && make run`，不受影響。

## 13. 12/17 白天：去掉 attention 前後的 TRANSPOSE（F1、F2）

不用改 RTL。板上 5 筆合計 **4498 ms → 4157 ms**（5/5 PASS，bitstream 和 overnight 相同）；RTL 模擬 55.19 M / 54.10 M → 51.80 M / 50.28 M（第 1 / 2 筆）。詳細過程在 `Final_project/optimization_log.md`。

- 為什麼不用 strided LOAD_X：第 2 層 K 的 FC 輸出（t167）和下一個 Q 的 FC 輸出（t170）被 planner 放在同一塊，K 的原始資料在 BMM 之前就被蓋掉。
- **F1**：FC → RESHAPE → TRANSPOSE(0,2,1,3)。FC 讀回時直接寫 TRANSPOSE 的輸出（head-major：`(n / D) * L * D + m * D + n % D`），RESHAPE / TRANSPOSE 在 wrapper 直接跳過。只有在 TRANSPOSE 輸出那塊記憶體上的其他張量「FC 之前就不再被讀」或「TRANSPOSE 之後才被寫」時才做（`DstFree`，依 planner 的位址和每個張量的最後讀取 op 檢查）。每次推論 6 次（第 2、5 層的 K / Q / V）。
- **F2**：P·V 的 BatchMatMul → TRANSPOSE(0,2,1,3)。目的地和 P 重疊，不能直接寫；改成每個 head 以 token-major 寫在 BMM 自己的輸出 buffer，TRANSPOSE 只記 `LazyCopy`，`reshape.cc` 把它往下接，FC 用 `LazyTake` 直接讀。`LazyFlush` 改成 `memmove`（接起來的來源和目的地在 planner 裡可能重疊）。每次推論 8 次。
- 驗證：host VERIFY 模式下，被跳過的 op 照樣真的跑一次，和融合寫出的結果逐位元比對（`fc_tr_checked`、`bmm_tr_checked`）。關掉 VERIFY 的 host 版本（板子走的路徑）另外放在筆電的 `host_nv/`（未提交），5/5 PASS、cmp 40/40。

## 14. 12/17 白天：VEC 列總和取代 MEAN（R1，改 NPU RTL）

板上 5 筆合計 **4157 ms → 4091 ms**（5/5 PASS，WNS +0.136 ns、WHS +0.009 ns）；RTL 模擬 51.80 M / 50.28 M → 50.88 M / 49.40 M。

- VEC 每 R 個結果（R = 輸出最後一維，`SET 0x5005`，0 = 關）加成一列，存進 `rsum_mem[256]`；STOP 之後用 `VEC rs1 = 3, rs2 = 列` 讀。START 時重新開始。
- 34 個 MEAN 中 30 個使用（LayerNorm 的 mean 和 variance）；其他（例如第一個 LayerNorm 前不是 VEC 的輸出）照原本的 NPU 列總和。
- 省得比預估少（約 0.9 M，不是 3.5 M）：MEAN 原本的時間有一大塊是把上一個 op 的輸出寫回 DDR（`fence.i`），下一個 SQDIFF 還是要讀那份資料，所以寫回只是移到後面。
- `host_sim/tb/tb_npu.v` 的 VEC 測試會比對 READ_RSUM；host 模擬器（`host_npu.cc`）也模擬了列總和。

## 15. 12/17：查表移到 Prepare（分支 `prep-tables`，`ea296b1`）

不用改 RTL。板上 5 筆合計 **4091 ms → 3846 ms**（5/5 PASS）；RTL 模擬 50.88 M / 49.40 M → 47.39 M / 46.90 M。

- ADD / SUB / SQUARED_DIFFERENCE 的兩張輸入換算表、SOFTMAX 的 exp 表、MEAN 的輸出門檻，都在該 node 的 Prepare 結束後建好（`bert_plan.cc` `PrepareTables`、`fast_ops.h` `PrepareScaled` / `PrepareSoftmax` / `MeanPrepare`）。原本是第一次 Invoke 建好後跨推論沿用，現在 Invoke 之間完全不保留資料。
- MEAN 門檻先用公式估計再逐步修正，Prepare 在模擬裡約 53 M cycles（純二分搜尋要 146 M，會超過 simtest 的 cycle 預算）。host 驗證版會對每個可能的總和和 float 公式逐一比對。
- `Invoke()` 期間重建的表：5 筆、fuzz、cmp 都是 0 次（`tables built during Invoke`）。

## 16. 12/17：LayerNorm 在 NPU 上算（分支 `ln-fuse`，`c8073b6`，改 NPU RTL）

板上 5 筆合計 **3846 ms → 3031 ms**（5/5 PASS，WNS +0.100 ns、WHS +0.014 ns）；RTL 模擬 47.39 M → 37.26 M（第 1 筆）。NPU 資源：LUT 9,194、FF 6,327、RAMB36 50、RAMB18 54、DSP 170。

LayerNorm 的 11 個 op：a 殘差 ADD → x、a+1 MEAN、a+2 SQUARED_DIFFERENCE、a+3 MEAN、a+4 ADD(eps)、a+5 RSQRT → rs、a+6 MUL(rs, gamma) → g、a+7 MUL(x, g)、a+8 MUL(mean, g)、a+9 SUB(beta, mm)、a+10 ADD(xm, bb)。

- **a（keep 模式）**：VEC 不經 FIFO（no-FIFO，送滿 N 個元素自己停），結果 word 依序寫進 B_mem，同時算列總和。x 不寫回記憶體（板子版把 x 標成 phantom，任何其他讀取都會中止）。
- **a+2（UseB 模式）**：b 直接用 B_mem 裡的 x，不重新載入、也不讀回結果，只要列總和。a+1、a+3 的 MEAN 用列總和。
- **a+6～a+9**：板子上不執行。**a+10**：VEC 種類 4，a 串流是 gamma（每行），b 是 B_mem 的 x，每列的 {rs, mean} 用 `SET 9` 先送進 lnR；NPU 依序算 g、xm、mm、bb、out，每一步用該 op 自己的量化參數（MUL 用新的 `npu_rq` 模組，SUB 用 lnT / lnC 查表，最後的 ADD 用 VEC 原本的 requant）。管線 28 級，FIFO 水位改成 22。
- **條件**（`LnStatic`、`LnStart`、`LnTailOk`）：11 個 op 的種類與接法、gamma / beta 為常數、x / mean / 平方差 / g / xm / mm / bb 沒有其他讀者（依 graph 每個 op 的輸入檢查）、MUL 的 shift ≤ 0、offset 在 −256～255、C 是 4 的倍數且 ≤ 512、列數 ≤ 256。17 個 LayerNorm 中每次推論 15 個符合；不符合的是最後一層的 2 個（op 339、352 結尾，該層只算 CLS 那一列，形狀被縮減，元素數也低於 `LnTailOk` 的下限 4096）。
- **驗證**：`tb_npu.v` 新增 keep + 列總和、B_mem 留著的平方差、種類 4（C = 512 / 64，R = 8 / 37 / 125，慢讀、clamp 統計），ALL PASS。host 驗證版（`host_npu.cc` 模擬了 keep 與種類 4）照樣執行 a+6～a+10 原本的 op 並和融合結果逐位元比對（`ln_checked`）：5/5、fuzz 10、cmp 40/40；關掉 VERIFY 的 `host_nv`（板子走的路徑：x 不寫回、a+6～a+9 不執行）5/5、cmp 40/40。注意：驗證版要先複製 x、rs、mean，因為 a+6～a+9 真的執行時 planner 可能已經把那幾塊記憶體給別的張量用；板子版這段期間沒有任何寫入，所以不受影響。
- 實際省下約 10 M cycles／筆，比估計的 9 M 略多。

### 16.1 其他候選的結論

- **70 MHz**：當時判斷不可行（見 §11.7、§11.9）；後來改了 CPU 的 `lB_queue.v` 之後 70 MHz 可以過，見 §17。
- **增加 MAC**：見 §16.2 的 profile。
- **NPU 寫回 DDR**：要先問助教，問題草稿已交給使用者，尚未使用。

### 16.2 profile（RTL 模擬，`ln-fuse`，第 1 筆 37.0 M cycles）

| op | 次數 | cycles |
|---|---|---|
| FC | 50 | 18.46 M |
| BMM | 16 | 6.63 M |
| ADD（含 15 個 LayerNorm 後段） | 67 | 6.02 M |
| SQDIFF | 17 | 1.28 M |
| SOFTMAX | 8 | 1.26 M |
| MEAN | 34 | 0.95 M |
| 其他（MUL、RSQRT、SUB、TRANSPOSE、RESHAPE、未包裝 op + 直譯器） | | 2.40 M |

**增加 MAC 的結論：這次不做。** FC + BMM 佔 68%，但目前 16 lane 已用 128 個 DSP（全晶片 174 / 240）。加到 24 lane 要再 64 個 DSP（238 / 240），W_mem / C_mem 也要多約 25 個 BRAM tile（96 → 約 121 / 135），而 WNS 只剩 +0.100 ns；§11.7 提過 DSP 第一版就因佈局太擠讓 CPU 路徑超時。即使 timing 過，也只加快矩陣乘法本身（讀回 requant 結果的量不變），估計最多省約 4 M cycles／筆（約 10%），每試一次要 40 分鐘。要做的話建議先試「讀回加快」（§11.8），它不用多 DSP。

---

## 17. 12/17 晚上：70 MHz、W 預取、VEC READ 加快、P·V padding、AXI 讀取 2 筆在途

每一步都在前一步上面，分支是一條直線（都還沒 push）：

| 分支 / commit | 內容 | 板上 5 筆合計 |
|---|---|---|
| `main` `3a63a12` | LayerNorm 在 NPU 上算（65 MHz） | 3031 ms |
| `clk70` `a7fad4f` | 70 MHz（`platform_config.h`），CPU `lB_queue.v` 為 timing 改寫 | 2835 ms |
| `w-prefetch` `7311dd9` | GEMM 提早兩塊發 LOAD_W（`NPU_W_PREFETCH`） | 2712 ms |
| `4b71597` | NPU：VEC READ、READ_RSUM 在命令到的那一拍就回答 | 2644 ms |
| `sw-opt` `591ce55` | 非 A 層 P·V：softmax 直接寫補齊的 P、V 直接轉置進補齊的 buffer（`NPU_PV_PAD`） | — |
| `rd-pipe` `031376f` | NPU loader：前一個 burst 還在收資料時就送下一個位址（最多 2 個在途） | **2455 ms** |

`rd-pipe`：每筆 3.41～3.47 × 10⁷ cycles，5 筆 PASS，WNS +0.093 ns、WHS +0.009 ns。

### 17.1 各項說明

- **70 MHz**：只改 `PLATFORM_CLOCK_HZ`（助教在 Discord 同意以 5 MHz 為單位調整）。`build_SoC.tcl` 讀這個值設定 clk_wiz，UART Lite 的頻率參數跟著 BD 傳下去。build 時 Vivado 會改寫 `Platform/hw/srcs/sources_1/bd/MMIO/` 下的 `.bd`、`.xci`（頻率欄位），這些是產生物，不要 commit。75 MHz 剩下的最差路徑在 CPU（D-cache hit → BRAM DI、EX 分支 redirect → fetch PC、regfile → jalr target）。
- **`lB_queue.v`**：儲存陣列加倍成 2×DEPTH、指標自然遞增、陣列不接 reset，寫入放在獨立的 always。count / full 的邏輯不變。RTL 模擬 cycle 數差 1～2。
- **W 預取**：`npu_gemm.cc` 在 RUN(t) 之後先發 LOAD_W(t+2)，W 的兩個 bank 輪流用。
- **P·V padding**：第 1、4 層的 P·V（M = 125、K = 125）原本要 `pack_rows` 把每列補到 128 byte，再 `TransposeRowsColumns` 轉置 V。現在 softmax 讀 NPU FIFO 時直接把 P 寫成每列 128 byte（後面補 0），BatchMatMul 用 4×4 byte 區塊把 V 轉置成每列 128 byte（補 0），NPU 直接讀。補的 0 對內積沒有貢獻，結果逐位元相同；host 驗證版仍寫出原本的 P 並和 reference 比對。只有在 softmax 的輸出唯一的讀者是這個 BatchMatMul（當 LHS、沒有 adj、int8）時才這樣做。
- **AXI 讀取 2 筆在途**：NPU 的 AXI 介面、位寬、ID、AXI 設定都沒有改，只是不等前一個 burst 收完就送下一個 AR（AXI 協定允許；interconnect 不收時會用 ARREADY 擋住）。資料依序回來。`NPU read` 從 9.01 M beat / 10.23 M cycle 變成 9.01 M / 9.09 M。RTL 模擬（`sim_main.cpp`）和 `tb_npu.v` 的 slave 都改成可以收多個 AR。

### 17.2 試過沒用的

- **X_mem 重複使用**（相鄰 FC 讀同一個輸入時跳過 LOAD_X）：每次推論只有 2 次機會（第 1、4 層的 Q/K），約 3 萬 cycles，不值得。
- **補齊 buffer 先用 `cbo.zero` 清**：RTL 模擬沒有差別。
- **Q/K/V 合併成一個 FC**：三者輸出的 zero point 不同（−3、0、−13），不能合併。

### 17.3 profile（RTL 模擬，`rd-pipe`，第 1 筆 32.2 M cycles）

| 函式 | cycles |
|---|---|
| `npu_gemm_impl` | 17.94 M（其中等 RUN 2.8 M、LOAD_X 0.9 M、LOAD_W 0.7 M） |
| `fastops::Vec` | 3.80 M（其中 no-FIFO 模式等引擎做完 1.9 M） |
| `fastops::LnTail` | 1.90 M |
| `SoftmaxInt8Fast` | 1.30 M |
| `BatchMatMulEval`（V 轉置） | 0.81 M |
| `QuantizedMeanOrSum` | 0.76 M |

GEMM 已經是 MAC 數量的上限（256 MAC/拍，整個模型約 3.1 G MAC ≈ 12.2 M cycles）。剩下的候選每項都只有約 3%：VEC 引擎一拍兩個元素（RTL 大改）、75 MHz（要改好幾條 CPU 路徑）。


## 18. 12/17 深夜：`-flto`（自訂 project.mk）

- `Platform/sw/project.mk` 用 `git add -f` 放進 repo（助教同意有自訂編譯設定時這樣做）。內容是助教的預設值，加上一行 `override COMMON_FLAGS = <Makefile 原本的旗標> -flto`，所以 TFLM 也一起做 LTO。
- 只對 app/project 做 LTO（`APP_DEFINES += -flto`）：RTL 模擬 32.19 M → 32.14 M，幾乎沒差。全部做：31.66 M。
- 板上：5 筆 2455 ms → **2385 ms**，5/5 PASS，bitstream 不變。
- 換編譯旗標之後要清 `Platform/build/sw/obj`，不然會沿用舊的 object。

## 19. 12/18：softmax 倒數加快、Prepare 多建幾張表

不用改 RTL，bitstream 和 §17 相同。RTL 模擬 31.66 M → **30.30 M**；板上 5 筆 2384 ms → **2287 ms**（5/5 PASS，每筆 3.19～3.24 × 10⁷ cycles）。

| commit | 內容 | RTL 模擬 |
|---|---|---|
| `807bcd6` | softmax 每列的倒數（gemmlowp `GetReciprocal`）改成 `fastops::Reciprocal`：同樣的牛頓法，用 32-bit 整數寫開。對所有 x > 0（2³¹ 個）和 gemmlowp 比過，0 個不同；x ≤ 0 時照原本的函式算。VERIFY 版每次都比對 | 31.41 M |
| `804bc0d` | `ScaledTables` 在 Prepare 建表時順便記下兩張表的最小 / 最大值，`Scaled()` 不用每次掃 256 格 | 30.87 M |
| `df9378c` | int8 TANH、RSQRT：輸出只由輸入那一個 byte 決定，Prepare 用 TFLM 原本的 kernel 對 256 種輸入各算一次存成表，`Invoke()` 查表。VERIFY 版每個元素都和原本的 kernel 比對 | 30.30 M |

注意：`RuntimeShape({256})` 會被當成「256 維」的建構子；一維 shape 要寫 `RuntimeShape(1, &dim)`。

### 19.1 profile（RTL 模擬，`df9378c`，第 1 筆 30.3 M cycles）

| 函式 | cycles | 說明 |
|---|---|---|
| `npu_gemm_impl` | 17.95 M | 等 RUN 2.85 M、同步 LOAD_X 0.88 M、等 LOAD_W 0.72 M，其餘是每塊 tile 的 READ_C / SET 和讀回 |
| `fastops::Vec` | 3.80 M | 其中 1.92 M 是 no-FIFO 模式等引擎做完（每拍 1 個元素，軟體無法再快） |
| `fastops::LnTail` | 1.90 M | FIFO 讀回，卡在引擎每拍 1 個元素 |
| `SoftmaxEval` | 1.71 M | 大部分是 SMX 讀回 |
| `EvalMean` | 0.80 M | 大部分在 `MeanTable::Lookup` 的二分搜尋 |
| `BatchMatMulEval` | 0.80 M | 第 1、4 層 P·V 的 V 轉置（`PadTransposeV`） |
| `Scaled` | 0.62 M | |
| `GemvRowInt8` | 0.52 M | |

### 19.2 MEAN 分桶索引、DstFree（分支 `mean-bk`、`dstfree`）

板上 5 筆 2287 ms → **2252 ms**（5/5 PASS，每筆 3.14～3.17 × 10⁷ cycles，bitstream 不變）。

| commit | 內容 | RTL 模擬（第 1 / 2 筆） |
|---|---|---|
| `9de5305` | MEAN 的門檻查詢：Prepare 把「門檻所在的範圍」（lo[1]～lo[nq−1]）分成 1024 格，每格記下起點對應的輸出；`Invoke()` 查格子後往前比 0～1 次。第一版把整個 [−128n, 127n] 分格，門檻全擠在少數格子裡，反而變慢。host 驗證版對每組參數的所有總和比對 float 公式和舊的二分搜尋 | 29.89 M / 29.38 M |
| `db883b6` | `DstFree`（F1 融合的檢查，第一次推論時每個 FC 算一次）先比生命週期再算位址重疊，不用對每個張量算 byte 數。結果相同，只影響第 1 筆 | 29.60 M / 29.37 M |

### 19.3 試過沒用的：V 的 FC 直接寫出 V^T

第 1、4 層把 V 的 FC 運算元對調（權重放 X_mem、token 當 W lane），直接寫出補齊的 V^T，省掉 `PadTransposeV`（約 0.8 M）。結果相同，但 FC 本身多了約 0.8 M：權重 256 KB 要分 3 次同步 LOAD_X，加上 512 列、每列 128 byte 的寫回。總共沒有變快，沒有提交（patch 在筆電 `~/AAML/Final/fc_vt_attempt.patch`）。

### 19.4 75 MHz

12/17 的時序報告裡，75 MHz 會失敗的路徑幾乎都是 CPU 的 MEM 階段 stall 扇出到前端指令佇列的 CE（4006 條裡有 3842 條）。要修必須改 CPU 管線，凍結前來不及驗證，沒有做。
