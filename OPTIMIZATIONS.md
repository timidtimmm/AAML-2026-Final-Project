# AAML 2026 Final Project — BERT-Medium 軟硬體協同加速完整優化紀錄

> 本文件彙整從最原始 repo（`2bebea9`）至最終驗證版本（`a30d5a1`, **`130.000 MHz`**, **5 筆 `485 ms`**, `5/5 ALL OUTPUTS PASS`）所執行的**所有軟硬體優化、數據演進、Fmax 極限分析、驗證方法與合規稽核**，供製作期末簡報與報告使用。

---

## 0. 專案總覽與最終成果

| 指標 | 原始純軟體 TFLM (`65 MHz`) | Baseline 參考下界 (`SIMD 4 MAC/cyc`) | `91ad2b6` (`115 MHz`, Read-Only AXI) | `7e7ab43` (`130 MHz`, AXI4 Burst WB) | **最終版本 (`a30d5a1`, `130 MHz`)** |
|---|---:|---:|---:|---:|---:|
| 單筆 inference cycles | `5.26 × 10¹⁰` | `~4.3 × 10⁹` | `3.93–4.02 × 10⁷` | `2.07–2.17 × 10⁷` | **`1.20–1.31 × 10⁷`** |
| 單筆 inference 時間 | `~810 s` | `~66 s` | `341–349 ms` | `159–166 ms` | **`92–100 ms`（平均 `97 ms`）** |
| 5 筆公開測資總 cycles | `~2.63 × 10¹¹` | `~2.15 × 10¹⁰` | `197,757,374` | `104,949,698` | **`63,077,392`** |
| 5 筆公開測資總時間 | `~4,050 s` (≈ 67.5 分) | `~331 s` | `1,719 ms` | `807 ms` | **`485 ms`** |
| 加速倍數（vs 純軟體） | `1×` | `~12.2×` | `~2,356×` | `~5,018×` | **`~8,350×`** |
| 加速倍數（vs SIMD 參考下界） | — | `1×` | `~192×` | `~410×` | **`~680×`** |
| 正確性（Arty A7-100T 實板） | PASS | — | `5/5 PASS` | `5/5 PASS` | **`5/5 ALL OUTPUTS PASS`（tolerance `0.0001`）** |
| NPU AXI Write 行為 | — | — | Read-Only (`0` beats) | AXI4 Burst Writeback | **AXI4 Burst Writeback（`<= 16`-beat, 4 outstanding）** |

> **註（vs `7e7ab43`）**：時脈同為 `130 MHz`，5 筆總 cycles 由 `104,949,698` 降至 **`63,077,392`（`-39.9%`）**，總時間由 `807 ms` 降至 **`485 ms`（`1.66×` 加速）**。主要來自 D-cache 一次清空、I-cache 循序預取、17 個 LayerNorm 各合併成一段 NPU 程式、NPU 執行 GATHER 與轉置，以及 FFN 第二個 FC 跳過全零輸入欄。

### 最終版本 5 筆公開測資實板結果

| Test Case | Output[0] (Golden) | Output[1] (Golden) | Status | Cycles | Time (`130 MHz`) |
|---|---:|---:|---|---:|---:|
| `public_test_0` | `0.076653` (`0.076653`) | `0.204408` (`0.204408`) | PASS | `12,460,315` | `95 ms` |
| `public_test_1` | `0.101352` (`0.101352`) | `0.186522` (`0.186522`) | PASS | `12,016,948` | `92 ms` |
| `public_test_2` | `0.017034` (`0.017033`) | `0.096242` (`0.096242`) | PASS | `12,634,183` | `97 ms` |
| `public_test_3` | `0.094539` (`0.094539`) | `0.215480` (`0.215480`) | PASS | `12,848,434` | `98 ms` |
| `public_test_4` | `0.030661` (`0.030661`) | `0.160120` (`0.160120`) | PASS | `13,117,512` | `100 ms` |
| **Total (5 samples)** | — | — | **5/5 PASS (0 FAIL)** | **`63,077,392`** | **`485 ms`** |

### 最終硬體時序與資源使用率（Digilent Arty A7-100T, Vivado 2024.1）

| 項目 | 數值 | 備註 |
|---|---|---|
| CPU / NPU 時脈 | **`130.000 MHz`** (`7.692 ns`) | 單一 clock domain，無獨立 NPU clock |
| `synth_1` Critical Warnings | **`0`** | 已修復 `NPU.v` `v_rend_r` multi-driver |
| Setup Slack (`WNS` / `TNS`) | **`+0.110 ns` / `0.000 ns`** | `0 / 165,853` failing endpoints |
| Hold Slack (`WHS` / `THS`) | **`+0.007 ns` / `0.000 ns`** | `0 / 165,697` failing endpoints |
| Pulse Width (`WPWS` / `TPWS`) | **`+0.206 ns` / `0.000 ns`** | `0 / 51,643` failing endpoints |
| Slice LUTs | `40,595 / 63,400` (**`64.03%`**) | — |
| Slice Registers (FF) | `41,137 / 126,800` (**`32.44%`**) | — |
| Block RAM Tile | `122 / 135` (**`90.37%`**) | 含真實 1-tile BootROM、256 KiB `X_mem`、24-lane `W/C_mem`、SMX LUT |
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
| `ded87f2` | 65 MHz | GEMM 每拍 2 列 DSP48E1 packed MAC（256 MAC/cycle） | 單筆 `6.92–7.09 × 10⁷` | `5,367 ms` | `1.07×` |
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
| `4ff24e9`–`5239bec` | 90→110 MHz | 擴至 **24 lanes**、**256 KiB `X_mem`**、`vec-quad`/`ln-dual`/`smx-dual`、`Q·Kᵀ` chain LUT、硬體 `q_csum`、`sm_pad4`、4 KB LUTRAM D-cache（註：AXI WB 於 `5afec56` 暫時移除） | *(AXI WB 版 `100 MHz` 達 `947 ms`；當時為求保守先移除，重新檢視規則後於 `7ec23b9` 恢復)* | — | — |
| `5afec56`–`3cd0c61` | 115 MHz | 移除 AXI writeback（Read-Only）+ 展開式 FIFO 讀回 + Iterative Divider + 8 KB 同步 I-cache + D-cache posted store-hit write buffer | `197,757,374` | `1,719 ms` | Read-Only `115 MHz` |
| **`7ec23b9`–`7e7ab43`** | **130 MHz** | **恢復 NPU AXI4 burst writeback（`<=16`-beat, 4 outstanding, 2D stride, 64-entry `vfifo` + `cbo.inval`）** + 4-stage `npu_mul32_qph` + 5-stage `DSP_Multiplier` + posedge `Register` + 8-bank `xpk`/6-bank `ww`/`run_q` 複製 + 切斷 `mem_confirmed_hit_i -> IB_queue` + `BTB` distributed RAM + ID-stage `jalr_target_match`/`EX_is_jalr` + 修復 `v_rend_r` multi-driver | `104,949,698` | `807 ms` | `2.13×` vs 115 MHz |
| `cbac5bb`–`901d46b` | 125 MHz | D-cache `fence.i` 一次清空取代逐條 `cbo.inval`、I-cache 循序預取（`icache_stream.v`）、17 個 LayerNorm 各合併為一段 NPU 程式、NPU 執行 GATHER / 轉置 / 單列 requantize、縮短 CPU 與 NPU 臨界路徑 | `70,353,703` | `562 ms` | `1.44×` |
| **`a30d5a1`** | **130 MHz** | **FFN 第二個 FC 跳過全零輸入欄**；load queue 改窄計數器、store buffer 去除 tag compare 致能，130 MHz 時序收斂 | **`63,077,392`** | **`485 ms`** | **`1.16×`** |

---

## 2. NPU 硬體加速器架構優化（`Platform/hw/srcs/NPU.v`）

1. **GEMM 陣列擴展至 24 Lanes × 2 Rows/Cycle（384 INT8 MAC/cycle）**
   - 從最初 16 lanes、單列 4 MAC/cycle，擴展為每條 lane 4 組串接 `DSP48E1`（`npu_dsp_pair`），單拍同時算出兩列（row `a` 與 row `b`）各 8 個乘積，**共 384 INT8 MAC/cycle**（24 × 2 × 8，理論峰值 **`49.92 GMAC/s` @ 130 MHz**）。
   - `C_mem` 拆為單寫入埠管線（`cw_en`/`cw_addr`/`cw_data`）推入 `RAMB18E1`，減少寫入衝突與邏輯面積。
   - 支援硬體 `ones row`（`rs1[16]`）與 `ones weight`（`rs1[17]`），直接在陣列內完成 zero-point 修正項計算。
2. **256 KiB 統一 4-Bank `X_mem`（複用為 `B_mem`）**
   - 將輸入暫存器擴至 64K words（256 KiB），拆為 `X0_lo`/`X0_hi`/`X1_lo`/`X1_hi` 四顆 16K×32-bit bank。
   - 在 VEC / LayerNorm 模式下，`X1_lo` 直接複用為 `B_mem[0..16383]`，免除額外 BRAM 並支援殘差 ADD 結果留駐 NPU。
3. **全非同步雙緩衝與背景串流管線**
   - `W_mem`（2 bank × 512 word）、`C_mem`（2 bank × 256 列）支援雙緩衝：計算 tile `t` 的同時，`LOAD_W` 預載 tile `t+2`（`NPU_W_PREFETCH`），CPU 讀回 tile `t-1`。
   - `LOAD_X` 支援非同步模式（`rs2[30]=1`）：`VEC` / `SMX` 可在 `a` 尚未載完時提前啟動，逐元素確認 `run_xa + 2 <= x_widx` 才發送。
   - 指令互鎖（`cmd_pend`）：資源忙碌時自動暫緩，兼顧相容性與吞吐量。
4. **AXI Read 2-Burst Pipelining & AXI4 Burst Writeback（`7ec23b9`–`7e7ab43`）**
   - Loader 一般載入最多保持 **2 筆 AXI read burst 在途**（跳欄的短 burst 最多 8 筆），不等前一筆 `RLAST` 就提前送出下一筆 `ARADDR`，大幅隱藏 DDR3 延遲。
   - 恢復 **AXI4 burst writeback**（`M_AXI_AW`/`W`/`B`，最高 **16-beat burst**、最多 **4 筆寫入在途**、支援 2D stride 與 **64-entry `vfifo`**）；NPU 寫回前由 CPU 執行 `cbo.inval` 維持 D-cache 一致性，免除 CPU 透過 FIFO 逐 word `sw` 回寫 DDR3 的瓶頸，5 筆總 cycles 由 `197.76M` 驟降至 **`104.95M`（`-46.9%`）**。
5. **硬體 Requantization 管線（`QSTART` 9-Stage）與輸出 LUT / Column Sum**
   - 實作與 TFLM `gemmlowp` 逐位元等價的 `MultiplyByQuantizedMultiplier` + `offset` + `clamp`，將 4 個 int8 打包寫入 **64-entry `vfifo`**。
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
9. **欄跳過（FFN 第二個 FC）**
   - `QSTART` 輸出時記錄每條 lane 是否出現過 −128 以外的值（`q_alive`），CPU 每個 tile 用一個 `READ_C` 讀回，組成 2048 bit 的欄位 bitmap。
   - `LOAD_X`（`rs2[29]=1`）整列讀入，但只把 bitmap 標示的欄緊密寫進 `X_mem`，列尾補 −128（zero point，貢獻為 0）。
   - `LOAD_W`（`rs2[31]=1`）掃描 bitmap，對每個留下的欄發一個短 burst，讀取依欄排列的權重；一個 `W_mem` bank 可同時放多個 tile，`RUN` 以 `rs2[23:16]` 指定起始位置。
10. **低延遲交握（Fast Command Ack）**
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
   - 每次推論涵蓋全部 17 個 LayerNorm：`ADD` 結果 `x` 留駐 `B_mem` 免寫回 DRAM → `SQDIFF` 直接讀 `B_mem` → 兩次 `MEAN` 直接讀 `READ_RSUM` → 最後 5 op 交由 `VEC kind=4` 一次算完。
4. **`Q·Kᵀ → Scale → Mask → Softmax` 鏈結 LUT（`NPU_QKT_CHAIN`）**
   - 利用 `QSTART` 的 256-entry 輸出 LUT 將後續 scale/mask 折疊於 `Q·Kᵀ` 輸出階段，減少 DRAM 來回搬移。
5. **`TRANSPOSE` / `RESHAPE` 零拷貝融合與 `DstFree` 檢查**
   - `FC → RESHAPE → TRANSPOSE`（`NPU_FC_TRANSPOSE`）：`Q/K/V` FC 讀回時直接寫成 head-major 排列，省去 `RESHAPE` 與 `TRANSPOSE`。
   - `BMM → TRANSPOSE`（`NPU_BMM_TRANSPOSE`）：`P·V` 讀回時直接寫成 token-major，後續 op 直接消費（`LazyTr`）。
   - `DstFree` 檢查 tensor lifetime 後才覆寫，確保對任何模型排程皆 100% 安全。
6. **A 層 `P·V` 單列 Column Sum（G1/G2 `q_csum`）與 `P·V` 補齊（`NPU_PV_PAD`）**
   - 當 `P` 全列相同時，`P·V` 只需 `V` 的行總和；G2 直接取用 `V` 投影時硬體累加的 `q_csum`，無須重讀 `V`。
   - 第 1、4 層 `P·V` 的 `K=125` 補齊至 128 byte：NPU 寫出 Softmax 結果時直接補 −128（zero point，貢獻為 0），`V` 的轉置由 NPU 乘以單位矩陣完成，免除 CPU 複製與轉置。
7. **FFN 第二個 FC 跳過全零輸入欄（`NPU_FC_SKIP`）**
   - 第一個 FC 經過 ReLU 後，輸出有 75–97% 等於 zero point；同一欄在每一列都為零時，該欄對所有輸出的貢獻為 0，因此輸入與權重都不讀取、不計算。
   - 判斷依據是每次推論的實際數值（由 NPU 逐一檢查），留下的欄照原公式計算，對任何輸入皆逐位元相同；零欄少於 25% 時改走完整計算。
8. **展開式 CPU FIFO 讀回（`npu_gemm.cc`）**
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
| FFN 第二個 FC 的權重依欄排列 | `bert_plan.cc`（`BuildSkipFcs`、`TransposeWeights`） | 將 8 個 512 × 2048 的權重另存一份轉置排列（共 8 MiB），供 `Invoke()` 只讀取需要的欄；只改變排列，數值不變 |
| Softmax 快速 bit-exact 倒數 | `fast_ops.h` / `softmax.h` | 加速 per-row scale 計算，經全範圍比對與原公式逐位元相同 |
| `-flto` 全專案連結最佳化 | `Platform/sw/project.mk` | 啟用 GCC Link-Time Optimization，額外省 ~3% cycles |
| `.sbss` / `.sdata` 開機清零 | `Platform/sw/runtime/linker.ld` | 修正小於 8 byte 全域變數未歸零導致板子上規劃器異常之 bug |
| `fence.i` 批次快取寫回 | `npu_hw.h` (`NPU_CLEAN_ALL_MIN`) | NPU 讀取 ≥ 4 KB 前改用 `fence.i` 搭配 posted write-back 一次清完整顆 D-cache，取代逐條 `cbo.clean` |

---

## 5. CPU 微架構改造與 `65 MHz → 130 MHz`（+100.0%）時序收斂工程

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

### 5.4 `115 MHz → 130 MHz` 時序收斂關鍵修改（`7ec23b9`–`7e7ab43`）
- **NPU（`NPU.v`）**：4-stage `npu_mul32_qph` 獨立 DSP48E1 乘法器、零比較器 RDBP、2-stage SMX max、`S_RC1A` + `c_q_rc` 隔離 `C_mem` BRAM 與 `rc_grp`、預註冊 `Kw_m1_r` 與 `v_rem_*_r`、解耦 `M_AXI_RVALID` 與 `bw_data`、複製 8-bank `xpk_0..7` / 6-bank `ww_*` / 6-bank `run_q_0..5` / 12-way `v7_g`/`v8_g`/`l8_g_arr` / 6-way `binit_g`、移除 `v_rend_r`/`v_row_r`/`v_rnext_r` multi-driver（`synth_1` Critical Warnings 歸零）。
- **CPU / 快取（`Backend_top.v`, `Exec.v`, `ALU_top.v`, `DSP_Multiplier.v`, `PipelineCtrl.v`, `Register.v`, `dcache_pro.v`, `icache_plus.v`, `BTB.sv`）**：posedge `Register.v` + WB bypass、5-stage `DSP_Multiplier.v`（`MREG=1, PREG=1`）、融合 4:1 `ALU_src1/2_r` 與顯式 3-stage barrel shifter、`PipelineCtrl.v` 切斷 `mem_confirmed_hit_i -> admit_stall/IB_queue`、`dcache_pro.v` `LUT6` tag compare 與扁平化 `ns_is_idle`、`icache_plus.v` `f0` 改接 `mem_addr[11:5]`、`BTB.sv` distributed RAM + `LUT6` chunk compare、ID-stage `jalr_target_match` 與 ID→EX `EX_is_jalr`、2-stage CPU/bridge reset tree。

### 5.5 `speedup` 階段的時序修改（`a5eab39`–`a30d5a1`）
- **NPU**：requantization 的 rounding shift 拆成兩級；VEC 與 row sum 路徑縮短。
- **CPU**：barrel shifter 的結果在最後一級才併入 ALU；branch compare 使用獨立的運算元路徑；`lsu_queue.v` 的 32-bit 計數器改為實際需要的寬度，並將 empty / full 改為暫存器。
- **D-cache**：寫回旗標改為暫存器；store buffer 的資料每拍擷取，只由 `sb_vld` 決定是否有效，寫入致能不再經過 tag compare。
- 以上皆不改變行為與 cycle 數。

---

## 6. Ablation、實板 DDR3 延遲與 Fmax 極限分析

### 6.1 AXI4 Burst Writeback 效能增益

| 指標 | `timing-90mhz` (`90 MHz`, RO) | `91ad2b6` (`115 MHz`, RO) | **`7e7ab43` (`130 MHz`, AXI4 WB)** |
|---|---:|---:|---:|
| NPU 規模 | 16 lanes / 256 MAC/cyc | 24 lanes / 384 MAC/cyc | **24 lanes / 384 MAC/cyc** |
| CPU / NPU 時脈 | `90.000 MHz` | `115.000 MHz` | **`130.000 MHz`** |
| NPU 寫回方式 | CPU FIFO `sw` | CPU FIFO `sw` | **AXI4 Burst WB (`<=16`-beat, 4 outst.)** |
| 5 筆實板總 cycles | `150,721,708` | `197,757,374` | **`104,949,698`** |
| 5 筆實板總時間 | `1,674 ms` | `1,719 ms` | **`807 ms`（`2.13×` vs 115 MHz）** |

**關鍵洞見**：在 Read-Only AXI 下，4 KB LUTRAM D-cache 搭配真實 DDR3 MIG write-allocate 延遲成為最大瓶頸（`115 MHz` 實板 cycles 達 Verilator 的 `2.25×`）。改用 NPU **AXI4 burst writeback** 直接寫入 DDR3 並搭配 `cbo.inval` 維持一致性後，cycles 直接砍半（`-46.9%`），再疊加 `130.000 MHz` 時脈達成 **`807 ms`（平均 `161.5 ms`/sample）**。

### 6.2 `135 / 140 / 150 MHz` 時序探測與物理極限

在 `7e7ab43`（`130.000 MHz`, `WNS = +0.123 ns`）之上，進一步實測 8 輪高頻建置（`150 MHz × 1`、`140 MHz × 3`、`135 MHz × 4`）：

| 目標頻率 | 週期 | 結果 | 關鍵瓶頸 |
|---|---:|---|---|
| **`150.000 MHz`** | `6.667 ns` | `WNS = -1.187 ns` | 不可修改之 Xilinx IP `MMIO_i/smartconnect_0` 內部路徑失敗 **`-0.277 ns`** → 硬體物理上限 **`6.944 ns`（`144.0 MHz`）**，`145 MHz` 亦無法閉合 |
| **`140.000 MHz`** | `7.143 ns` | Pre-route `+0.075 ns` → Final **`-0.516 ns`** | 在 `90.4%` BRAM + `97.5%` DSP 下觸發 **`92.3%` 8×8 全域繞線擁塞**，Phase 4 Hold Fix 繞道造成 `~0.55 ns` 退化 |
| **`135.000 MHz`** | `7.407 ns` | Build #3 **`-0.210 ns`** / Build #4 **`-0.520 ns`** | 已落入 Artix-7 高利用率 `~0.5 ns` hold-fix / placement seed 震盪區間（不同路徑交替浮現，最多僅省 `~30 ms`） |
| **`130.000 MHz`** | `7.692 ns` | **`WNS = +0.123 ns`（`0` failing eps）** | **最佳可重現、零關鍵警告、實板 `5/5 PASS` 收斂點（`807 ms`）** |

### 6.3 最終版本的時脈選擇

| 時脈 | 版本 | WNS | WHS | 違規路徑 | 實板 5 筆 |
|---:|---|---:|---:|---:|---:|
| `120 MHz` | `901d46b` 前的開發版 | `+0.025 ns` | `+0.014 ns` | `0` | `69,982,520` cycles = `583 ms` |
| `125 MHz` | `901d46b` | `+0.089 ns` | `+0.005 ns` | `0` | `70,353,703` cycles = `562 ms` |
| **`130 MHz`** | **`a30d5a1`** | **`+0.110 ns`** | **`+0.007 ns`** | **`0`** | **`63,077,392` cycles = `485 ms`** |
| `135 MHz` | `a30d5a1` | `-0.215 ns` | `+0.017 ns` | `26` | 未通過時序，未採用 |

---

## 7. 四層驗證與助教規範合規性

### 四層驗證流程
1. **x86 逐位元驗證（`host_sim/`）**：`VERIFY=1` 針對每個快速 kernel 與 TFLM 原實作逐位元比對，並執行隨機輸入 `fuzz`/`cmp` 驗證 A/B 省略與 LayerNorm 融合結果完全等價。
2. **NPU 單元測試（`host_sim/tb/tb_npu.v` + iverilog）**：涵蓋 40 組隨機 GEMM、13 組非同步雙緩衝、26 組 FC 跳欄、16 組 VEC、6 組 LayerNorm（81,024 筆）、12 組 SMX，全部 **`ALL PASS`**（`0` errors）。
3. **Verilator 全 SoC RTL 模擬（`host_sim/rtl_sim/`）**：執行真實 `main.bin`（`public_test_0/1/2` `ALL OUTPUTS PASS`、`outside-DDR accesses: 0`）。
4. **Digilent Arty A7-100T 實板驗證**：以官方 `program.tcl` + `upload.py` 流程執行，確認 **`5/5 ALL OUTPUTS PASS`（`Total FAIL: 0`, `63,077,392` cycles = `485 ms` @ `130.000 MHz`）**。

### 助教規範合規稽核
- [x] **既有 AXI 介面未修改**：僅透過既有 `M_AXI_AW`/`W`/`B` 埠執行 burst writeback，未更動 AXI 位寬、數量、interconnect 或 memory map。
- [x] **未修改禁止檔案**：`build_SoC.tcl`、`.xdc`、`MMIO.bd`、`ip/*/*.xci`、`tflite-micro/`、`mcycle` 計數邏輯皆未修改。
- [x] **單一 clock domain**：CPU 與 NPU 共用 `130.000 MHz`（`PLATFORM_CLOCK_HZ` 以 `5 MHz` 增量設定）。
- [x] **Prepare 處理透明完整**：所有 `AllocateTensors()` 階段前處理皆明確列於 `README.md`，且不依賴輸入、不跨推論保留狀態。
- [x] **動態跳過數學等價**：FC 跳欄依當次推論的實際數值判斷，任何輸入下輸出皆與完整計算逐位元相同（助教允許的執行期動態跳過）。
- [x] **保留原始評測流程**：完整相容 `make prog`、`make run` 及 UART 選單（`t`）。
