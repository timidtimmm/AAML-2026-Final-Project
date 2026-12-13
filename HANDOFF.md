# BERT-Medium NPU 交接文件

更新日期：2026-12-14　最新 commit：`2d52306`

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

## 3. 硬體（`Platform/hw/srcs/NPU.v`）

AXI interface 沒有改。NPU 只從 DDR **讀**資料，不寫回；結果都由 CPU 讀回再存進記憶體，所以不用處理寫回時的 cache coherence。

| 單元 | 做什麼 | 重點 |
|---|---|---|
| GEMM | `C[m][n] = Σ_k W[n][k] · X[m][k]` | 16 lane，每 lane 每 cycle 做 4 個 MAC（共 64 MAC/cycle）。X_mem 32K word，W_mem 每 lane 512 word |
| ones row | 多算一列 `Σ_k W[n][k]` | 用來修正 input 的 zero point |
| ones weight（RUN `rs1[17]`） | 把 W 全當成 1，算出 `Σ_k X[m][k]` | 用來修正 BMM 另一邊的 zero point |
| requant（QSTART） | `MultiplyByQuantizedMultiplier` + offset + clamp | 和 TFLM 的 gemmlowp 寫法逐位元相同；每 4 個 int8 打包成一個 word 放進 FIFO |
| VEC | ADD、SUB、MUL、SQUARED_DIFFERENCE | 第 e 個元素讀 `a[(e/Ha)%Pa]` 和 `b[(e/Hb)%Pb]`，本模型所有 broadcast 形狀都能表示；兩張 256 格的表 + requant；每 cycle 處理 1 個元素 |
| FIFO | 16 個 word，QSTART 和 VEC 共用 | 水位依實際延遲設定（QSTART < 10、VEC < 12），避免溢位 |

**NPU 指令（funct3）**：1 LOAD_X（`rs2[31]=1` 時改載入 B_mem）、2 LOAD_W、3 RUN、4 READ_C、5 QSTART、6 SET（參數和查表）、7 VEC（START / READ / STOP）

## 4. 軟體

| 檔案 | 內容 |
|---|---|
| `Platform/sw/project/npu_gemm.cc` | FC 和 BMM 共用的 GEMM driver：tiling、cache clean、zero point 修正、讀回結果 |
| `Platform/sw/project/fast_ops.h` | element-wise 運算：資料夠多就交給 VEC，不然用 CPU 版（一樣逐位元正確） |
| `Platform/sw/project/npu_hw.h` | NPU 指令、cache clean、memory barrier |

`tflm_patches/` 裡改過的 TFLM 檔案：

| 檔案 | 改了什麼 |
|---|---|
| `reference/fully_connected.h`、`reference/integer_ops/fully_connected.h` | int8 FC 改走 NPU（這版 TFLM 的 int8 FC 實際寫在 `integer_ops` 裡） |
| `reference/batch_matmul.h` | int8 BMM 改走 NPU |
| `reference/integer_ops/add.h`、`mul.h`，`reference/sub.h`，`micro/kernels/squared_difference.cc` | 改呼叫 `fast_ops` |
| `reference/reduce.h` | MEAN：連續加總一整列 |
| `reference/transpose.h` | TRANSPOSE：一次搬一整列 |
| `reference/softmax.h` | exp 改查表；遇到相同的差值就沿用前一個結果 |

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

## 8. 還可以做的優化（照預估效益排序）

| 做法 | 預估省下 | 說明 |
|---|---|---|
| GEMM 加寬到 32 lane | 約 2.6 × 10⁷ cycles | 用 Lab 3 的「一個 DSP 算兩個乘法」控制 LUT 用量；timing 風險比較高 |
| W double buffering | 約 1.0 × 10⁷ cycles | 算這一組的時候，同時載入下一組權重（Lab 2 O1 的重疊技巧） |
| SOFTMAX / MEAN 改由 NPU 做 | 數千萬 cycles | 要設計新的硬體單元 |
| 硬體 cache coherence | 數百萬到一千萬 cycles | 用 Lab 5 BE2 的做法；要改 block design 和 CPU，風險比較高 |

## 9. 常用指令

```bash
# 板上執行
cd Platform && make prog && make run          # 看到 Listening 按 CPU Reset，選單打 t

# 電腦上驗證（約 2 秒 / 筆）
cd host_sim && make src && make && ./bert_host run && ./bert_host fuzz 20

# NPU 單元測試
cd host_sim/tb && iverilog -g2012 -o t.vvp tb_npu.v ../../Platform/hw/srcs/NPU.v && vvp -n t.vvp

# 整個系統的 RTL 模擬（約 0.9M cycles / 秒）
cd host_sim/rtl_sim && make run BIN=../../Platform/build/sw/main.bin CYCLES=450000000
```

## 10. 交件前要做的事

- README.md 要補上：改了哪些 TFLM 檔案（都放在 `tflm_patches`）、NPU 架構、host_sim 工具怎麼用。
- 截止時間是 2026-12-24 10:00，以 `main` 最後一個 commit 的時間為準。
- 截止後一定要把 repo 改成 public，否則 0 分。
