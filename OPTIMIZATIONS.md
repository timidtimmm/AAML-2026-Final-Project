# AAML 2026 Final Project — BERT-Medium 軟硬體協同加速完整優化紀錄

> 本文件彙整從最原始 repo（`2bebea9`）至最終繳交版本（`3cd0c61`, **`115.000 MHz`**, 嚴格 Read-Only AXI, `5/5 ALL OUTPUTS PASS`）所執行的**所有軟硬體優化、數據演進、驗證方法與合規稽核**，供製作期末簡報與報告使用。

---

## 0. 專案總覽與最終成果

| 指標 | 原始純軟體 TFLM (`65 MHz`) | Baseline 參考下界 (`SIMD 4 MAC/cyc`) | **最終版本 (`3cd0c61`, `115.000 MHz`)** |
|---|---:|---:|---:|
| 單筆 inference cycles | `5.26 × 10¹⁰` | `~4.3 × 10⁹` | **`3.93–4.02 × 10⁷`** |
| 單筆 inference 時間 | `~810 s` | `~66 s` | **`341–349 ms`** |
| 5 筆公開測資總 cycles | `~2.63 × 10¹¹` | `~2.15 × 10¹⁰` | **`197,757,374`** |
| 5 筆公開測資總時間 | `~4,050 s` (≈ 67.5 分) | `~331 s` | **`1,719 ms`** |
| 加速倍數（vs 純軟體） | `1×` | `~12.2×` | **`~2,356×`** |
| 加速倍數（vs SIMD 參考下界） | — | `1×` | **`~192×`** |
| 正確性（Arty A7-100T 實板） | PASS | — | **`5/5 ALL OUTPUTS PASS`（tolerance `0.0001`）** |
| NPU AXI Write 行為 | — | — | **嚴格 Read-Only（`WB beats written: 0`）** |

> **註（最佳實板里程碑對照）**：在嚴格 Read-Only AXI 合規前提下，先前 `timing-90mhz`（`228c905`, `90.000 MHz`, 16-lane, 32 KB D-cache）實板為 `150,721,708` cycles = **`1,674 ms`**（`~2,419×`）；最終 `115.000 MHz`（`3cd0c61`, 24-lane, 256 KiB `X_mem`, 4 KB LUTRAM D-cache, 8 KB I-cache）時脈提升 **+27.8%**（相較原始 `65 MHz` 提升 **+76.9%**），實板 `197,757,374` cycles = **`1,719 ms`**。兩者的差距來源已分析於 [§6 Ablation 與實板分析](#6-ablation-與實板-ddr3-延遲分析)。

### 最終版本 5 筆公開測資實板結果（`board_115mhz_nowb.log`）

| Test Case | Output[0] (Golden) | Output[1] (Golden) | Status | Cycles | Time (`115 MHz`) |
|---|---:|---:|---|---:|---:|
| `public_test_0` | `0.076653` (`0.076653`) | `0.204408` (`0.204408`) | PASS | `40,170,749` | `349 ms` |
| `public_test_1` | `0.101352` (`0.101352`) | `0.186522` (`0.186522`) | PASS | `39,296,003` | `341 ms` |
| `public_test_2` | `0.017034` (`0.017033`) | `0.096242` (`0.096242`) | PASS | `39,352,358` | `342 ms` |
| `public_test_3` | `0.094539` (`0.094539`) | `0.215480` (`0.215480`) | PASS | `39,403,170` | `342 ms` |
| `public_test_4` | `0.030661` (`0.030661`) | `0.160120` (`0.160120`) | PASS | `39,535,094` | `343 ms` |
| **Total (5 samples)** | — | — | **5/5 PASS (0 FAIL)** | **`197,757,374`** | **`1,719 ms`** |

### 最終硬體時序與資源使用率（Digilent Arty A7-100T, Vivado 2024.1）

| 項目 | 數值 | 備註 |
|---|---|---|
| CPU / NPU 時脈 | **`115.000 MHz`** | 單一 clock domain，無獨立 NPU clock |
| `synth_1` Critical Warnings | **`0`** | — |
| Setup Slack (`WNS` / `TNS`) | **`+0.100 ns` / `0.000 ns`** | `0 / 156,953` failing endpoints |
| Hold Slack (`WHS` / `THS`) | **`+0.008 ns` / `0.000 ns`** | `0 / 156,797` failing endpoints |
| Pulse Width (`WPWS` / `TPWS`) | **`+0.206 ns` / `0.000 ns`** | `0 / 46,722` failing endpoints |
| Async Default (`setup` / `hold`) | **`+0.784 ns` / `+0.283 ns`** | `0 / 6,473` failing endpoints |
| Slice LUTs | `38,094 / 63,400` (**`60.09%`**) | Logic: `31,482`, LUTRAM: `6,612` (`34.80%`) |
| Slice Registers (FF) | `36,680 / 126,800` (**`28.93%`**) | — |
| Block RAM Tile | `122 / 135` (**`90.37%`**) | 用於 256 KiB `X_mem`、24-lane `W/C_mem`、SMX LUT |
| DSP48E1 | `234 / 240` (**`97.50%`**) | 幾乎用滿整顆 Artix-7 100T DSP |

---

## 1. 從原始 Repo 到最終版本的完整演進時間軸（實板實測）

| 階段 / Commit | 時脈 | 關鍵改動 | 5 筆總 Cycles（或單筆） | 5 筆總時間 | 階段加速 |
|---|---:|---|---:|---:|---:|
| `2bebea9` | 65 MHz | 原始純軟體 TFLM（無加速器） | 單筆 `5.26 × 10¹⁰` | `~4,050 s` (估) | — |
| `64a106f` | 65 MHz | NPU 初版：16-lane INT8 GEMM（FC + BMM） | 單筆 `4.02 × 10⁹` | `~309 s` (估) | `13.1×` |
| `2a61298` | 65 MHz | 非矩陣運算改寫 bit-exact 快速整數 kernel | 單筆 `1.44 × 10⁹` | `~111 s` (估) | `2.8×` |
| `efca86c` | 65 MHz | 硬體 requantization (`QSTART`)；broadcast 查表 | 單筆 `6.70 × 10⁸` | `~51.5 s` (估) | `2.2×` |
| `161ce5f` | 65 MHz | NPU 新增 `VEC` 單元處理 element-wise 運算 | 單筆 `3.67 × 10⁸` | `~28.2 s` (估) | `1.8×` |
| `835304c` | 65 MHz | `VEC` 結果串流進 FIFO，CPU 免乾等 | 單筆 `3.35 × 10⁸` | `~25.8 s` (估) | `1.10×` |
| `2d52306` | 65 MHz | `QSTART` 也走 FIFO；BMM row sum 改 NPU 算 | 單筆 `3.19 × 10⁸` | `~24.5 s` | `1.05×` |
| `5779d81` | 65 MHz | 修復 `linker.ld` `.sbss` 清零；啟動 `bert_plan`（A/B 省略）+ SMX + 非同步雙緩衝 | 單筆 `~9.07 × 10⁷` | `7,008 ms` | `~3.5×` |
| `d4d2b43` | 65 MHz | D-cache posted write-back + RSQRT/MEAN cache | 單筆 `7.64–7.86 × 10⁷` | `5,951 ms` | `1.18×` |
| `bb611a3` | 65 MHz | `bert_plan` 分析移到 Prepare；加速 pack/transpose | — | `5,764 ms` | `1.03×` |
| `ded87f2` | 65 MHz | GEMM 每拍 2 列 DSP48E1 packed MAC（128 MAC/cycle） | 單筆 `6.92–7.09 × 10⁷` | `5,367 ms` | `1.07×` |
| `37dfb33` | 65 MHz | 8-deep posted WB + `fence.i` 批次寫回 + G1/G2 colsums + 非同步 `LOAD_X` + T1/T2 cache | `292,421,364` | `4,498 ms` | `1.19×` |
| `6995f4c` | 65 MHz | `FC/BMM -> TRANSPOSE` 零拷貝融合（`FcWritesTransposed` / `LazyTr`） | `270,210,056` | `4,157 ms` | `1.08×` |
| `27caec1` | 65 MHz | `VEC` 硬體列總和（`READ_RSUM`）取代 MEAN 重讀 | `265,933,721` | `4,091 ms` | `1.02×` |
| `b5b3422` | 65 MHz | 查表 / softmax exp / MEAN 門檻移至 Prepare | `250,017,641` | `3,846 ms` | `1.06×` |
| `7988590` | 65 MHz | **15 個 LayerNorm 全鏈在 NPU 計算（`B_mem` 留駐）** | `197,077,874` | `3,031 ms` | `1.27×` |
| `f4197d5` | **70 MHz** | CPU/NPU 時脈提升至 70 MHz（重構 `lB_queue`） | `~198.8M` | `~2,840 ms` | `1.07×` |
| `aa25bc4` | 70 MHz | GEMM 權重提前預載（`NPU_W_PREFETCH`） | `189,886,482` | `2,712 ms` | `1.05×` |
| `21505b7` | 70 MHz | `VEC READ` / `READ_RSUM` 單拍回覆 | — | `~2,640 ms` | `1.03×` |
| `b965fc7` | 70 MHz | P·V 128B 補齊 + NPU AXI 讀取 2 burst 在途 | `171,860,285` | `2,455 ms` | `1.08×` |
| `433fbe4` | 70 MHz | 全專案啟用 `-flto`（自訂 `Platform/sw/project.mk`） | `166,970,959` | `2,385 ms` | `1.03×` |
| `991964e` | 70 MHz | Softmax 快速 bit-exact 倒數 + TANH/RSQRT Prepare 查表 | `160,074,071` | `2,286 ms` | `1.04×` |
| `7a436bf` | 70 MHz | MEAN 1024-bucket 分桶索引 + `DstFree` 檢查 | `157,673,353` | `2,252 ms` | `1.02×` |
| `82184c5` | 70 MHz | `VEC` dual-issue + `SMX` 4× max / 2× sum pass A | `148,992,615` | `2,128 ms` | `1.06×` |
| `350feb3` | 70 MHz | 直連 EX-to-NPU dispatch + 組合邏輯 1-cycle `VEC READ`/`SET` | `145,399,758` | `2,077 ms` | `1.02×` |
| `a9b3a03` | **75 MHz** | CPU/D-cache 關鍵路徑最佳化 | `147,716,432` | `1,969 ms` | `1.05×` |
| `7bb3780` | **80 MHz** | `DIV_out` 暫存、`BranchUnit` 簡化、隔離 `WB_fwd_rd` | `148,798,929` | `1,859 ms` | `1.06×` |
| `3093058` | **85 MHz** | D-cache WE 與 NPU SMX `max_mem` 時序修正 | `149,805,340` | `1,762 ms` | `1.06×` |
| `228c905` | **90 MHz** | 註冊 `lru_1b`、扁平化 `cs_is_idle`/`data_vld`（16-lane, 32 KB D-cache） | `150,721,708` | **`1,674 ms`** | `1.05×` |
| `4ff24e9`–`5239bec` | 90→110 MHz | 擴至 **24 lanes**、**256 KiB `X_mem`**、`vec-quad`/`ln-dual`/`smx-dual`、`Q·Kᵀ` chain LUT、硬體 `q_csum`、`sm_pad4`、4 KB LUTRAM D-cache（註：實驗性 AXI WB 已於 `5afec56` 完全移除） | *(AXI WB 版 `100 MHz` 曾達 `947 ms`，因不合規已移除)* | — | — |
| **`5afec56`–`3cd0c61`** | **115 MHz** | **移除 AXI writeback（嚴格 Read-Only）** + 展開式 FIFO 讀回（Verilator `17.87M` cycles/sample）+ Iterative Divider + 8 KB 同步 I-cache + D-cache posted store-hit write buffer (`RAM64X1D`) + NPU `QSTART` 9-stage / SMX 預遮罩與零 carry 飽和 | **`197,757,374`** | **`1,719 ms`** | **嚴格合規 `115 MHz`** |

---

## 2. NPU 硬體加速器架構優化（`Platform/hw/srcs/NPU.v`）

1. **GEMM 陣列擴展至 24 Lanes × 2 Rows/Cycle（192 INT8 MAC/cycle）**
   - 從最初 16 lanes、單列 4 MAC/cycle，擴展為每條 lane 4 組串接 `DSP48E1`（`npu_dsp_pair`），單拍同時算出兩列（row `a` 與 row `b`）各 8 個乘積，**共 192 INT8 MAC/cycle**（理論峰值 **`22.08 GMAC/s` @ 115 MHz**）。
   - `C_mem` 拆為單寫入埠管線（`cw_en`/`cw_addr`/`cw_data`）推入 `RAMB18E1`，減少寫入衝突與邏輯面積。
   - 支援硬體 `ones row`（`rs1[16]`）與 `ones weight`（`rs1[17]`），直接在陣列內完成 zero-point 修正項計算。
2. **256 KiB 統一 4-Bank `X_mem`（複用為 `B_mem`）**
   - 將輸入暫存器擴至 64K words（256 KiB），拆為 `X0_lo`/`X0_hi`/`X1_lo`/`X1_hi` 四顆 16K×32-bit bank。
   - 在 VEC / LayerNorm 模式下，`X1_lo` 直接複用為 `B_mem[0..16383]`，免除額外 BRAM 並支援殘差 ADD 結果留駐 NPU。
3. **全非同步雙緩衝與背景串流管線**
   - `W_mem`（2 bank × 512 word）、`C_mem`（2 bank × 256 列）支援雙緩衝：計算 tile `t` 的同時，`LOAD_W` 預載 tile `t+2`（`NPU_W_PREFETCH`），CPU 讀回 tile `t-1`。
   - `LOAD_X` 支援非同步模式（`rs2[30]=1`）：`VEC` / `SMX` 可在 `a` 尚未載完時提前啟動，逐元素確認 `run_xa + 2 <= x_widx` 才發送。
   - 指令互鎖（`cmd_pend`）：資源忙碌時自動暫緩，兼顧相容性與吞吐量。
4. **AXI Read 2-Burst Pipelining（嚴格 Read-Only）**
   - Loader 最多保持 **2 筆 AXI read burst 在途**，不等前一筆 `RLAST` 就提前送出下一筆 `ARADDR`，大幅隱藏 DDR3 延遲。
   - `M_AXI_AWVALID`、`M_AXI_WVALID`、`M_AXI_WLAST` 永久拉 `0`，`M_AXI_AWLEN = 8'h00`，嚴格維持 read-only AXI。
5. **硬體 Requantization 管線（`QSTART` 9-Stage）與輸出 LUT / Column Sum**
   - 實作與 TFLM `gemmlowp` 逐位元等價的 `MultiplyByQuantizedMultiplier` + `offset` + `clamp`，將 4 個 int8 打包寫入 32-entry `vfifo`。
   - 支援 256-entry 輸出查表（`qlut0..3`, `q_lut_en`），用於 `Q·Kᵀ` 後接 Scale/Mask 融合。
   - 內建硬體行總和累加器 **`q_csum`**（`NPU_READ_C(1<<10, l)`），在 `QSTART` 輸出 `V` 時同步累加各 column sum，省去 CPU 讀回時再掃描一次。
   - 為閉合 `115 MHz`，將 `C_mem` 24:4 mux + `chan+row` 預加與最終加法拆為兩級（8→9 stage）。
6. **`VEC` 引擎（Quad-Issue：4 elements/cycle）與硬體 Row Sum**
   - 支援 `ADD`、`SUB`、`MUL`、`SQUARED_DIFFERENCE`，硬體位址產生器以 `(Ha, Pa, Hb, Pb)` 完整表達所有 broadcast 規則。
   - 從 1 element/cycle 升級至 **dual-issue（2/cyc）** 再到 **quad-issue（4/cyc）**（四份 256-entry LUT 副本 `vt1/vt2_{_,b,c,d}`），並支援平行預先計算 `v_xa_1/2/4` 閉合 `115 MHz`。
   - 輸出階段同步計算每列 int8 總和並寫入 `rsum_mem[0..255]`（`READ_RSUM`），供緊接著的 LayerNorm `MEAN` 直接使用。
7. **`SMX` Softmax 硬體引擎**
   - Pass A：背景串流尋找最大值與累加 `Σ accT[max - x]`，支援 **4× max / 2× sum per cycle**。
   - Pass B：支援 **dual-issue（2/cyc）** 與 `sm_pad4`（自動補齊至 4 的倍數 word），CPU 只需讀回每列 `sum` 算一次倒數寫回。
   - 為閉合 `115 MHz`，將 `(32'd1 << sb_ex6) - 1` 預註冊成 `sb_msk7`/`sb_half7`（省 10 個 `CARRY4`），並將 32-bit `sb_r - 128` 飽和簡化為零 carry 8-bit 判斷 `(|sb_r[31:8]) ? 8'd127 : {~sb_r[7], sb_r[6:0]}`。
8. **LayerNorm 尾段 5-op 融合管線（`ln-dual`）**
   - `VEC kind=4` 直接於 NPU 內串接最後 5 個 op（`MUL → MUL → MUL → SUB → ADD`），每個中間值均依原 op 量化參數精確 requant 成 int8，並與 `QSTART`/`SMX` 共用 32×32 DSP48E1 乘法器。
   - 支援 dual-issue（2 elements/cycle）。
9. **低延遲交握（Fast Command Ack）**
   - 直連 EX-to-NPU dispatch（移除額外暫存層）。
   - `fast_vread`、`fast_vpop`、`fast_set` 透過 1-bit shadow registers（`npu_state_idle_r`、`npu_state_vpop_r`、`vf_ne_r`）實現 **1-cycle 組合邏輯回覆**。
   - 將 `SET`、`LOAD_X`、`RUN`、`vread_slow_cmd`、`rsum_cmd` 自 `cmd_ok` 解耦，切斷高扇出關鍵路徑。

---

## 3. 數學等價圖層與演算法優化（`bert_plan.cc`、`fast_ops.h`、`npu_gemm.cc`）

1. **A：常數 Attention 動態跳過**
   - 檢查 8 個 attention block 中哪些 scale `MUL` 對全部 256 種 int8 輸入皆輸出同一常數（本模型 **8 層中有 6 層：0, 2, 3, 5, 6, 7**）。
   - 這些層的 Softmax 輸出在各 query row 完全一致，因此直接跳過 `Q`、`K`、`Q·Kᵀ`；`P·V` 與輸出投影只需計算 **1 列** 再由殘差 `ADD` 廣播。
2. **B：最後一層僅計算 `[CLS]`（row 0）**
   - 分類器只透過常數索引 `STRIDED_SLICE` 讀取最後一層輸出的第 0 列，故最後一層 attention 之後的所有運算（residual `ADD`、LayerNorm、FFN）只算 row 0（K/V 仍完整計算）。
3. **LayerNorm 11-op 全鏈融合（`NPU_LN_FUSE`）**
   - 每次推論涵蓋 15 個 LayerNorm：`ADD` 結果 `x` 留駐 `B_mem` 免寫回 DRAM → `SQDIFF` 直接讀 `B_mem` → 兩次 `MEAN` 直接讀 `READ_RSUM` → 最後 5 op 交由 `VEC kind=4` 一次算完。
4. **`Q·Kᵀ → Scale → Mask → Softmax` 鏈結 LUT（`NPU_QKT_CHAIN`）**
   - 利用 `QSTART` 的 256-entry 輸出 LUT 將後續 scale/mask 折疊於 `Q·Kᵀ` 輸出階段，減少 DRAM 來回搬移。
5. **`TRANSPOSE` / `RESHAPE` 零拷貝融合與 `DstFree` 檢查**
   - `FC → RESHAPE → TRANSPOSE`（`NPU_FC_TRANSPOSE`）：`Q/K/V` FC 讀回時直接寫成 head-major 排列，省去 `RESHAPE` 與 `TRANSPOSE`。
   - `BMM → TRANSPOSE`（`NPU_BMM_TRANSPOSE`）：`P·V` 讀回時直接寫成 token-major，後續 op 直接消費（`LazyTr`）。
   - `DstFree` 檢查 tensor lifetime 後才覆寫，確保對任何模型排程皆 100% 安全。
6. **A 層 `P·V` 單列 Column Sum（G1/G2 `q_csum`）與 `P·V` 補齊（`NPU_PV_PAD`）**
   - 當 `P` 全列相同時，`P·V` 只需 `V` 的行總和；G2 直接取用 `V` 投影時硬體累加的 `q_csum`，無須重讀 `V`。
   - 第 1、4 層 `P·V` 的 `K=125` 補齊至 128 byte：Softmax 輸出與 `PadTransposeV` 直接寫出補 0 對齊列（結合 `cbo.zero` 與迴圈分塊），免除額外複製與轉置。
7. **展開式 CPU FIFO 讀回（`npu_gemm.cc`）**
   - 以預計算位址指標 `obase + m0*ors + tile_off[t]` 與 stride 遞增，取代迴圈內觸發 RV32M `div`/`rem` 的 `at(m0+m, n0)`，並展開 `nl == 24` 讀回（Verilator `public_test_0` 由 `24.08M` 驟降至 `17.79M` cycles，**-26.1%**）。

---

## 4. Prepare（`AllocateTensors()`）階段前處理與軟體/編譯優化

> 以下處理僅依賴模型本身的靜態資訊（graph、shape、常數、量化參數），**不依賴任何輸入值**，亦**不跨推論保留狀態**；`tflm_runner` 只計時 `Invoke()`，所有處理皆於 README 完整標註。

| 處理項目 | 位置 | 說明 |
|---|---|---|
| `bert_plan` 圖分析與預設計畫 | `bert_plan.cc` (`AfterPrepare`) | 建立 8 個 attention block 拓撲、判定 A/B 條件、預算 `L=125` 計畫；每次 `Invoke()` 仍依實際 attention mask 動態確認 |
| Element-wise / Softmax 查表 | `bert_plan.cc` / `fast_ops.h` | 為每個 `ADD`/`SUB`/`SQDIFF` 建兩張 256 格表並記錄 min/max 供 `RangeBin` 計算；為 `SOFTMAX` 建 exp 表 |
| `MEAN` 單調門檻與 1024-bucket 索引 | `fast_ops.h` (`MeanPrepare`) | 預先求出每個 int8 輸出的最小總和門檻，切分 1024 格索引，`Invoke()` 查表約 1 次比較即得結果，免浮點運算 |
| `TANH` / `RSQRT` 256 格查表 | `tflm_patches/.../kernels/` | 於 Prepare 用原 kernel 窮舉 256 種輸入建表，`Invoke()` 直接查表 |
| FC `bias` 預折疊 | `bert_plan.cc` / `npu_gemm.cc` | 預先折疊 zero-point 相關常數項，減少執行期運算 |
| Softmax 快速 bit-exact 倒數 | `fast_ops.h` / `softmax.h` | 加速 per-row scale 計算，經全範圍比對與原公式逐位元相同 |
| `-flto` 全專案連結最佳化 | `Platform/sw/project.mk` | 啟用 GCC Link-Time Optimization，額外省 ~3% cycles |
| `.sbss` / `.sdata` 開機清零 | `Platform/sw/runtime/linker.ld` | 修正小於 8 byte 全域變數未歸零導致板子上規劃器異常之 bug |
| `fence.i` 批次快取寫回 | `npu_hw.h` (`NPU_CLEAN_ALL_MIN`) | NPU 讀取 ≥ 4 KB 前改用 `fence.i` 搭配 posted write-back 一次清完整顆 D-cache，取代逐條 `cbo.clean` |

---

## 5. CPU 微架構改造與 `65 MHz → 115 MHz`（+76.9%）時序收斂工程

### 5.1 D-cache（`dcache_pro.v`, `data_block32B.v`, `SDPBRAMD.v`, `way_32Bx512.v`）
- **新增 `cbo.zero`（`ZFILL` 狀態）**：完整覆寫 32B cache line 時直接填 0，避免先從 DDR 讀取。
- **8-Deep Posted Write-Back**：eviction 與 `fence.i` walk 寫回不阻塞等待 B 回應（最多 8 筆在途）；`cbo.clean`/`flush`/`inval`/`fence.i` 結束前等待全部寫入回應以確保一致性。
- **4 KB LUTRAM 資料陣列**：由 32 KB BRAM 縮為 64 sets (4 KB) 並將 data array 搬至分散式 `RAM64X1S`，釋放 BRAM 給 24-lane NPU（BRAM 使用率由 `96.3%` 降至 `90.37%`），並消除 tag `MUXF7`/`MUXF8`。
- **`INVAL` 狀態與 `non_idle_idx` 複製**：把 `invalidate`/`flush` 清標記延至下一拍，並將 `cs_is_idle`/`non_idle_idx` 拆為 per-way/per-half 副本降低扇出。
- **1-Entry Posted Store-Hit Write Buffer + 雙埠 `RAM64X1D` `SDPBRAMD`（`3cd0c61`）**：將 `IDLE` 狀態的 store hit 寫入延後一拍由暫存器驅動（附 byte-level forwarding），徹底切斷 `tag_eq → RAMS64E/WE` 關鍵路徑（**0 額外 cycle 懲罰**，同時把 CPU/cache 路徑全面移出 Top-10）。

### 5.2 I-cache（`icache_plus.v`, `tag_block19bx256.v`, `vld_block1bx256.v`, `way_32Bx256.v`）
- **One-Hot FSM 與 `cs0_*` Shadow 暫存器**：讓 `flush_i` 只佔最後一級 LUT。
- **縮減至 8 KB（128 sets）**：消除 `RAM256X1S` 的 `MUXF8`，`RAMS64E` 減半。
- **`hit_idle` 合併 LUT6 + `Fetch_ctrl` 去冗餘 `ibus_ready_i`**：切斷 `match1` 與 `inst_pc_reg` 連鎖扇出。
- **同步暫存輸出（`3cd0c61`）**：將 `vld_block1bx256` 與 `tag_block19bx256` 輸出註冊一拍對齊 `SDPBRAM`/`sram_ready`，消除 128:1 FF mux 與 `RAM128X1S` 組合延遲（**0 額外 cycle 懲罰**）。

### 5.3 CPU Core Pipeline
- **精簡 Iterative Divider（`SRTDivider.v`）**：將 16 階展開式除法器替換為 50 行 1-bit/cycle restoring divider（窮舉 `5,256` 筆 RV32M 測試 0 錯誤），**一次釋放 ~4,700 LUTs 與 ~3,650 FFs**。
- **`JALR` 繞過 ALU**：`control_target = {EX_mem_addr_out[31:2], 2'b00}`，避開 barrel shifter / ALU。
- **統一 `BranchUnit.v` 與雙輸出 `br_taken`/`br_taken_pc`**：合併有/無號比較並消除 Vivado `LUT1` buffer 串接。
- **2-Stage 管線化 16-Entry `BTB.sv`**：縮減一半項目並管線化寫入。
- **控制與前遞解耦**：`EX_done_no_npu` 與 `mem_busy_i` 隔離 `RAS`；預先計算 `EX_done=0/1` 兩支 `EX_fwd1/2_sel`；`Backend_top` `non_jalr_redir_pc` 合併為單一 `LUT5`；`lB_queue.v` 去 reset 且容量加倍以簡化指標。
- **移除 harmful `max_fanout` 與修正 `pc_reg`**：移除導致 `pc_reg` 分散佈局的 `max_fanout=16`。

---

## 6. Ablation 與實板 DDR3 延遲分析

在 `115.000 MHz`（`3cd0c61`）與 `90.000 MHz`（`228c905`）的實板數據對照中，觀察到一個非常值得在簡報中討論的系統瓶頸現象：

| 指標 | `timing-90mhz` (`90 MHz`) | `3cd0c61` (`115 MHz`) | 觀察 |
|---|---:|---:|---|
| NPU 規模 | 16 lanes / 128 MAC/cyc | 24 lanes / 192 MAC/cyc | 算力 **+50%** |
| CPU 時脈 | `90.000 MHz` | `115.000 MHz` | 頻率 **+27.8%** |
| D-cache 大小 | 32 KB (BRAM) | 4 KB (LUTRAM) | 讓出 BRAM 給 NPU |
| Verilator 單筆 cycles (DDR lat=6) | — | **`17.87M`** (`155 ms`) | 計算極快 |
| **實板單筆 cycles (Arty A7 DDR3)** | **`30.14M`** (`335 ms`) | **`40.17M`** (`349 ms`) | **實板比模擬多 2.25×！** |
| 5 筆實板總時間 | **`1,674 ms`** | **`1,719 ms`** | 幾乎打平 |

**原因與未來改進方向**：
1. 在嚴格 **Read-Only AXI** 限制下，NPU 所有中間輸出都必須經由「CPU FIFO 讀回 → CPU `sw` 寫入 → D-cache → DDR3」。
2. 當 D-cache 為 4 KB 且使用標準 write-allocate 時，真實 DDR3 MIG 延遲（遠高於 Verilator 預設 6 cycles）使得每次寫回 miss 都觸發額外 32B read-allocate 與 dirty eviction 停頓。
3. **未來可再大幅加速的方向（若不改硬體 AXI 介面）**：
   - 於 `npu_gemm.cc` 寫回完整 32B 對齊輸出 tile 前使用 `cbo.zero`，免除 DDR3 read-allocate。
   - 在 `bert_plan` / `batch_matmul` 針對極稀疏 Softmax（大量 `-128` zero-point）或小矩陣（`M=1`）改由 CPU 跳過零值計算。
   - 善用剩餘 LUT/FF 資源擴充非 BRAM 寫回緩衝或調整 16-lane/24-lane 與 D-cache 大小的 Pareto 最佳點。

---

## 7. 四層驗證與助教規範合規性

### 四層驗證流程
1. **x86 逐位元驗證（`host_sim/`）**：`VERIFY=1` 針對每個快速 kernel 與 TFLM 原實作逐位元比對，並執行隨機輸入 `fuzz`/`cmp` 驗證 A/B 省略與 LayerNorm 融合結果完全等價。
2. **NPU 單元測試（`host_sim/tb/tb_npu.v` + iverilog）**：涵蓋 40 組隨機 GEMM、13 組非同步雙緩衝、16 組 VEC、6 組 LayerNorm（81,024 筆）、12 組 SMX（149,950 筆），全部 **`ALL PASS`** 且強制斷言 **`WB beats written: 0, max outstanding writes: 0`**。
3. **Verilator 全 SoC RTL 模擬（`host_sim/rtl_sim/`）**：執行真實 `main.bin`（`public_test_0/1` `ALL OUTPUTS PASS`、`outside-DDR accesses: 0`），並於 `sim_main.cpp` 強制攔截任何 `n_awvalid || n_wvalid` 違規寫入。
4. **Digilent Arty A7-100T 實板驗證**：以官方 `program.tcl` + `upload.py` 流程執行，確認 **`5/5 ALL OUTPUTS PASS`（`Total FAIL: 0`）**。

### 助教規範合規稽核
- [x] **嚴格 Read-Only AXI**：`NPU.v` 中 `M_AXI_AWVALID`、`M_AXI_WVALID`、`M_AXI_WLAST` 永久為 `1'b0`（實驗性 AXI writeback 已於 `5afec56` 完整移除）。
- [x] **未修改禁止檔案**：`build_SoC.tcl`、`.xdc`、`MMIO.bd`、`ip/*/*.xci`、`tflite-micro/`、`mcycle` 計數邏輯皆未修改。
- [x] **單一 clock domain**：CPU 與 NPU 共用 `115.000 MHz`（`PLATFORM_CLOCK_HZ` 以 `5 MHz` 增量設定）。
- [x] **Prepare 處理透明完整**：所有 `AllocateTensors()` 階段前處理皆明確列於 `README.md`，且不依賴輸入、不跨推論保留狀態。
- [x] **保留原始評測流程**：完整相容 `make prog`、`make run` 及 UART 選單（`t`）。
