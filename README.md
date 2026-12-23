# Final Project: BERT-Medium Accelerator

在 TinyRISC-V SoC（Arty A7-100T）上加速 INT8 BERT-Medium（sequence length 125）。CPU 執行 TensorFlow Lite Micro（TFLM），主要運算由 NPU 完成。模型（`.tflite`）沒有修改。

## Additional Comment

- **編譯**：請使用 repo 內的 `Platform/sw/project.mk`（加入 `-flto`），以 `make prog && make run` 執行。Clock 為 130 MHz（`Platform/sw/app/platform_config.h`）。
- **AXI write channel**：NPU 以原有的 AXI master 介面的 write channel 寫回 DDR，已取得助教同意。AXI 介面、位寬、設定與數量都沒有更動。
- **計算省略**：A～D 對任何輸入都與完整計算逐位元相同，理由見下方「計算省略」。B 已於 12/3 經助教在 Discord 確認。
- **Prepare 階段的處理**：在 `AllocateTensors()` 執行、不計入 cycles 的處理全部列在下方「Prepare 階段的處理」，只使用模型本身的資料。
- **跨 inference 的狀態**：只保留兩個以 attention mask 為 key 的 memo（attention 的計算計畫、QKᵀ 之後的合併查表），key 完全相同才沿用，不同就重算；不保留任何 tensor 值或輸出。詳見「Prepare 階段的處理」最後一段。

## 成果

以 `make prog && make run` 在板上實測：

| 項目 | 結果 |
|---|---|
| Accuracy | 5 / 5 PASS（tolerance 0.0001） |
| Latency | 5 筆共 63,097,816 cycles = **485 ms**，平均每筆 97 ms |
| Clock | 130 MHz，CPU 與 NPU 使用同一個 clock |
| Timing | WNS +0.110 ns、WHS +0.007 ns、WPWS +0.206 ns，沒有 violation |
| LUT / FF | 40,596（64.03%）/ 41,137（32.44%） |
| BRAM / DSP | 122（90.37%）/ 234（97.50%） |

主要版本：

| 版本 | Clock | 每筆 cycles | 每筆時間 |
|---|---|---|---|
| 純軟體 TFLM | 65 MHz | 5.26 × 10¹⁰ | 約 810 s |
| 加入 GEMM array | 65 MHz | 4.02 × 10⁹ | 約 62 s |
| 加入 fast kernels、requantization、VEC | 65 MHz | 3.19 × 10⁸ | 約 4.9 s |
| 加入 softmax engine、計算省略 | 65 MHz | 9.07 × 10⁷ | 約 1.4 s |
| LayerNorm 改由 NPU 計算，提高 clock | 90 MHz | 3.0 × 10⁷ | 約 0.33 s |
| 24 lanes、AXI burst write-back | 130 MHz | 2.1 × 10⁷ | 約 0.16 s |
| **最終版本** | **130 MHz** | **1.26 × 10⁷** | **0.097 s** |

## 設計

```
        ┌────────── CUSTOM-0 instructions ──────────┐
        │                                           ▼
  RISC-V CPU（RV32IM）                       NPU（NPU.v）
  ├─ I-cache 8 KB + prefetch                 ├─ GEMM：24 lanes × 2 rows × 8 = 384 MAC/cycle
  └─ D-cache 4 KB                            ├─ X_mem 256 KB、W_mem / C_mem 各 2 banks
        │                                    ├─ QSTART：requantization + output LUT
        │                                    ├─ VEC：element-wise、LayerNorm
        │                                    ├─ SMX：softmax
        │                                    └─ AXI burst read / write-back
        │                                           │
        └────────── AXI ──── DDR3 ──── AXI ─────────┘
```

### NPU

- **GEMM**：每條 lane 使用 8 個 DSP48E1（兩兩串接），每個 DSP 同時計算 2 個 INT8 乘法。W_mem 與 C_mem 採用 double buffering，計算目前的 tile 時先載入後面的 weight。
- **QSTART**：requantization 與 TFLM 逐位元相同，並可在輸出時套用 256 格的 LUT、累加 column sum。
- **VEC**：計算 ADD、SUB、MUL、SQUARED_DIFFERENCE，支援 broadcast，每個 cycle 處理 4 個元素，同時累加 row sum 供 MEAN 使用。
- **SMX**：在 NPU 內完成 softmax 的最大值、exp 總和與輸出，CPU 只計算每列的倒數。
- **LayerNorm**：原本的 11 個 op 合併成一段 NPU 程式，中間 tensor 不必寫回 DDR。模型的 17 個 LayerNorm 全部適用。
- **資料搬移**：AXI read 可有多筆 burst 同時進行，write-back 每筆 burst 最多 16 beats、最多 4 筆同時進行。GATHER 與部分 TRANSPOSE 也由 NPU 完成。

### CPU 與 cache

- **D-cache**：新增 `cbo.zero`、posted write-back（最多 8 筆）與 store buffer，容量改為 4 KB。
- **I-cache**：新增循序 prefetch（`icache_stream.v`），容量改為 8 KB。`fence.i` 會清空 prefetch buffer。
- **Pipeline**：為了達到 130 MHz，縮短 ALU、forwarding、branch、multiplier、divider 等 critical path。

### Cache coherence

- **NPU 讀取前**：CPU 以 `cbo.clean` 或 `fence.i` 將 dirty data 寫回 DDR，並等待所有寫入完成。
- **NPU 寫回前**：CPU 以 `cbo.inval` 或 `fence.i` 清除 D-cache 中對應的 cache line。

### 軟體

- **減少資料搬移**：FC 與 BatchMatMul 直接以 TRANSPOSE 之後的排列輸出，省略後面的 RESHAPE 與 TRANSPOSE。
- **合併運算**：QKᵀ 之後的 scale 與 mask 由 QSTART 的 output LUT 一次完成。
- **Fast kernels**：MEAN、TANH、RSQRT 等 op 改用查表，不使用浮點運算。
- 以上合併只在 op 的連接方式、shape 與 tensor 使用範圍都符合條件時啟用，否則使用一般的計算方式。

### 計算省略

以下省略在數學上與完整計算等價，對任何輸入，輸出都逐位元相同。

- **A：Constant attention**。8 層中有 6 層（0、2、3、5、6、7），attention scale 的 MUL 對全部 256 種輸入都輸出同一個值，因此 softmax 的每一列都相同。這些層不計算 Q、K、QKᵀ，P·V 與 output projection 只計算一列，再由 residual ADD 廣播。
- **B：最後一層只計算 `[CLS]`**。分類器只讀取最後一層的第 0 列，因此最後一層 attention 之後只計算這一列，K、V 仍完整計算。助教已於 12/3 在 Discord 確認可行。
- **C：Padding truncation**。只有在當次的 int8 mask 能證明 padding 不影響輸出時才會啟用。本模型在公開測資與隨機測試中都沒有觸發，因此實際上計算完整的 125 個 token。
- **D：FFN 第二個 FC 跳過全零的 column**。輸入的某個 column 在每一列都等於 zero point 時，它對輸出的貢獻一定是 0，因此不讀取也不計算。NPU 在每次 inference 檢查實際數值，不做猜測，屬於助教允許的動態跳過。全零的 column 少於四分之一時，改用完整計算。

### Prepare 階段的處理

`tflm_runner` 只計算 `Invoke()` 的 cycles。以下處理在 `AllocateTensors()` 執行一次，不在計時範圍內：

| 處理 | 位置 | 內容 |
|---|---|---|
| Graph 分析 | `bert_plan.cc`：`AfterPrepare()` | 找出 8 個 attention block，判斷「計算省略」的 A、B 是否成立，並決定每個 op 需要計算的 shape |
| Element-wise 與 softmax 查表 | `bert_plan.cc`：`PrepareTables()`<br>`fast_ops.h`：`PrepareScaled`、`PrepareSoftmax` | 每個 ADD、SUB、SQUARED_DIFFERENCE node 的輸入換算表，以及每個 SOFTMAX node 的 exp 表 |
| MEAN 的輸出門檻 | `fast_ops.h`：`MeanPrepare` | 每個 int8 輸出值對應的最小列總和，並建立 1024 格索引 |
| TANH、RSQRT 查表 | `tanh.cc`：`TanhPrepare`<br>`elementwise.cc`：`PrepareAbsRsqrt` | 以 TFLM 原本的 kernel 計算全部 256 種輸入 |
| LayerNorm 合併的參數 | `bert_plan.cc`：`PrepareFusions()` | 確認 11 個 op 可以合併，並整理量化參數與查表 |
| QKᵀ 之後的合併查表 | `bert_plan.cc`：`BuildChainLut()` | 將 scale、mask、softmax 輸入合併成一張 256 格的表。`Invoke()` 會比對當次的 mask，不同就重建 |
| FC bias 預先計算 | `bert_plan.cc`：`StaticInit()` | 將只和 weight 有關的常數項 `input offset × Σ W[n][k]` 加入 bias |
| **FFN weight 重新排列** | `bert_plan.cc`：`BuildSkipFcs()`、`TransposeWeights()` | 將 8 個 512 × 2048 的 weight 另存一份 transpose 後的排列（共 8 MiB），數值不變。用於「計算省略」的 D |
| Tensor 使用範圍 | `bert_plan.cc`：`PrepareFusions()` | 記錄哪些 tensor 仍會被讀取，用來確認能否直接寫入後面的 buffer |

- 這些處理只使用模型本身的資料（graph、shape、常數、量化參數），不使用任何輸入或中間結果。
- 不同 inference 之間不保留任何 tensor 值或輸出。只保留兩個由當次 attention mask 決定的 memo：`Finalize()` 的計算計畫（key 為 `PlanKey`，`bert_plan.cc`）與 `BuildChainLut()` 的合併查表（key 為 mask 值）。兩者都是 mask 的純函數，key 完全相同才沿用，不同就重新計算，因此結果與每次重算相同。

### 其他修改

| 位置 | 內容 |
|---|---|
| `Platform/sw/app/platform_config.h` | `PLATFORM_CLOCK_HZ` 改為 130 MHz（以 5 MHz 為單位） |
| `Platform/sw/runtime/linker.ld` | 將 `.sbss`、`.sdata` 加入開機清零的範圍，修正小型全域變數沒有初始化的問題。Memory map 沒有更動 |
| `Platform/sw/project.mk` | 加入 `-flto`，其餘設定與預設相同。**請使用 repo 內的這份檔案編譯** |
| `Platform/sw/project/tflm_ops.cc` | 註冊 op 之後呼叫 `bertplan::Install()` |
| `Platform/sw/tflm_patches/` | 除了 `fully_connected.h`、`batch_matmul.h`，也包含其他 op 的 kernel |
| CPU、cache（`sources_1/imports/`） | 見上方「CPU 與 cache」 |

- NPU 沿用原有的 AXI master 介面，結果以原有的 write channel 寫回 DDR。**AXI 介面、位寬、設定與數量都沒有更動。**
- `build_SoC.tcl`、block design、`.xdc`、AXI bridge、memory map 與 `mcycle` 都沒有更動。
- 變更 clock 後，Vivado 會在 build 時自動改寫 `sources_1/bd/MMIO/` 下的 `.bd` 與 `.xci`，這些變更不需要 commit。

## 目錄

| 路徑 | 內容 |
|---|---|
| `Platform/hw/srcs/NPU.v` | NPU |
| `Platform/hw/srcs/sources_1/imports/` | CPU、cache |
| `Platform/sw/project/npu_gemm.cc`、`npu_hw.h` | NPU driver：tile 切分、排程、指令編碼 |
| `Platform/sw/project/fast_ops.h` | Element-wise、softmax、LayerNorm、MEAN 等 kernel |
| `Platform/sw/project/bert_plan.cc` | Graph 分析、計算省略與 op 合併 |
| `Platform/sw/tflm_patches/` | 修改過的 TFLM kernel |
| `host_sim/` | 驗證工具，不影響板上的程式 |

## 驗證

| 方法 | 內容 |
|---|---|
| 板上測試 | `make prog && make run`，5 筆公開測資全部 PASS |
| x86 逐位元比對（`host_sim/`） | 每個 fast kernel 都和 TFLM 原本的 kernel 比對，並以隨機輸入比較省略前後的輸出 |
| NPU unit test（`host_sim/tb/`） | 以隨機測資驗證 GEMM、VEC、SMX、LayerNorm 與 column skipping |
| 完整系統模擬（`host_sim/rtl_sim/`） | 以 Verilator 執行板上使用的 `main.bin` |
