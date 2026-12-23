# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

### Prepare（`AllocateTensors()`）階段做的處理

`tflm_runner` 只計算 `Invoke()` 的 cycle；`AllocateTensors()`（所有 op 的 Prepare）在計時之外，整個程式只跑一次，5 筆測資共用。我們在 Prepare 階段多做了下面這些事，其餘的處理都在 `Invoke()` 裡：

| 處理 | 位置 | 內容 |
|---|---|---|
| `bert_plan` 的圖分析與預設計畫 | `Platform/sw/project/bert_plan.cc` 的 `AfterPrepare()`（開關 `NPU_PLAN_IN_PREPARE`，在 `bert_plan.h`） | 在最後一個被包裝的 op 的 Prepare 結束後：讀模型 graph（op 種類、輸入輸出、shape、常數、量化參數），找出 8 個 attention block，判斷哪些 attention scale MUL 對 256 種輸入都輸出同一個值（A）、分類只用第 0 個 token（B），並建好「attention 不截短（L = 125）」時每個 op 要算的形狀和可以跳過的 op |
| element-wise 查表 | `bert_plan.cc` 的 `PrepareTables()`（每個 op 自己的 Prepare 結束後呼叫）、`fast_ops.h` 的 `PrepareScaled` / `PrepareSoftmax` | 每個 ADD / SUB / SQUARED_DIFFERENCE node 的兩張 256 格輸入換算表、每個 SOFTMAX node 的 exp 表，用該 node 在 Prepare 算好的量化參數和 TFLM 原本的公式建好，同時記下兩張表各自的最小值和最大值（`Invoke()` 用來算出要 requantize 的值的範圍，建單調查表）。`Invoke()` 以 node 編號取用並比對完整的參數；對不上才當場重建（host 驗證版遇到就中止，5 筆、fuzz、cmp 都是 0 次） |
| MEAN 的輸出門檻 | `fast_ops.h` 的 `MeanPrepare` / `MeanTable` | int8 MEAN 的輸出是列總和的單調函數。對每組（scale、bias、輸出 zero point、元素數）找出每個輸出值的最小總和，再把門檻所在的範圍分成 1024 格建索引；`Invoke()` 查索引後大約比一次就得到結果，不用 float 運算。host 驗證版會對所有可能的總和（−128·n～127·n）逐一和 float 公式比對 |
| TANH / RSQRT 查表 | `tflm_patches/.../kernels/tanh.cc` 的 `TanhPrepare`、`tflm_patches/.../kernels/elementwise.cc` 的 `PrepareAbsRsqrt` | int8 TANH 和 RSQRT 的輸出只由輸入的那一個 byte 決定。Prepare 用 TFLM 原本的 int8 kernel 對 256 種輸入各算一次，存成表；`Invoke()` 直接查表。host 驗證版每個元素都和原本的 kernel 比對 |
| LayerNorm 合併的參數 | `bert_plan.cc` 的 `PrepareFusions()` | 檢查哪些 LayerNorm（11 個 op）可以合併成一段 NPU 程式：接法、形狀、常數、中間張量有沒有別的 op 讀。符合的先把量化參數與查表整理好 |
| QKᵀ 合併查表 | `bert_plan.cc` 的 `BuildChainLut()` | QKᵀ 之後的 scale、加 mask、softmax 輸入這幾步，對 int8 輸入是一張 256 格的表。Prepare 先依「mask 沒有遮任何位置」（量化後的 0）建好；`Invoke()` 會比對當筆實際的 mask 值，不同就當場重建 |
| FC 的 bias 預先折疊 | `bert_plan.cc` 的 `StaticInit()`（`FoldedBias`） | FC 公式裡只和權重有關的常數項 `輸入 offset × Σ W[n][k]` 先加進 bias，`Invoke()` 不必每次重算。權重總和由 NPU 計算，使用的都是模型常數 |
| FFN 第二個 FC 的權重換排列 | `bert_plan.cc` 的 `BuildSkipFcs()` / `TransposeWeights()`（開關 `NPU_FC_SKIP`） | 把 8 個 512 × 2048 的權重另外存一份「同一欄放在一起」的排列（共 8 MiB），讓 `Invoke()` 可以只讀需要的欄。只改變排列順序，數值不變，也不讀任何輸入 |
| 張量生命週期清單 | `bert_plan.cc` 的 `PrepareFusions()` | 列出 FC 到 TRANSPOSE 之間仍要保留的張量，`Invoke()` 只需比對位址就知道能不能直接寫進後面的 buffer |

- 這些只用到模型本身的資料（graph 結構、shape、常數、量化參數），不讀任何輸入或中間結果的值，所以在 Prepare 做和在第一次 `Invoke()` 做，結果完全一樣。
- 每次 `Invoke()` 仍然會用當筆輸入實際算出來的 int8 attention mask 檢查一次：只有 mask 讓「截短 attention（C）」不成立時（本模型的 int8 mask 在公開測資和隨機測試裡都是全部同一個值，所以每筆都是這種情況），才直接使用 Prepare 建好的計畫；否則照原本的方式當場重建。所以對任何輸入，輸出都和完整計算逐位元相同。
- 把 `NPU_PLAN_IN_PREPARE` 設成 0，就回到「第一次 `Invoke()` 才分析」的寫法。

### 數學等價的計算省略

A、B 的條件只取決於模型結構和量化參數；D 依照每次推論的實際數值判斷。對任意輸入，輸出都與完整計算逐位元相同。

- **A：常數 attention**。8 層中有 6 層（0、2、3、5、6、7），attention scale 的 MUL 對 256 種可能的輸入都輸出同一個值，softmax 的每一列都一樣。這些層不計算 Q、K、QKᵀ，P·V 與輸出投影只算一列，再由殘差 ADD 廣播回去。
- **B：最後一層只算 `[CLS]`**。分類器只讀最後一層輸出的第 0 列，所以最後一層 attention 之後的運算只算這一列（K、V 照常全部計算）。助教已於 12/3 在 Discord 確認可以。
- **D：FFN 第二個 FC 跳過全零的輸入欄**。輸入的某一欄在每一列都等於 zero point（代表實數 0）時，這一欄對所有輸出的貢獻一定是 0，所以不讀也不算。是不是全零由 NPU 在當次推論檢查每一個值決定，不做猜測，符合助教允許的「執行期依據輸入進行數學等價的動態跳過」。細節見下方「範本以外的修改」。
- **不跨推論保留任何資料**：查表和 MEAN 門檻都只在 Prepare 依模型參數建立（見上表），`Invoke()` 之間沒有任何依輸入內容累積的快取。

### 範本以外的修改

- **`Platform/sw/runtime/linker.ld`**：把 `.sbss` / `.sdata` 收進開機清零的範圍。原本 8 byte 以下的全域變數開機時不會清成 0，導致 planner 在板子上無法啟動。memory map 沒有更動。
- **CPU 微架構（D-cache，`dcache_pro.v` 等）**：
  - `cbo.zero`：整條 cache line 會被完整覆寫時，直接配置成 0，不先從 DDR 讀進來。
  - posted write-back：寫回 dirty line 時不等 DDR 的 B 回應就繼續（最多 **8** 筆在途）。`fence.i` 的整個 cache 寫回流程也一樣用 posted 寫入，最後才等全部回應。`cbo.clean`、`cbo.flush`、`cbo.inval` 與 `fence.i` 會等所有寫入完成，所以 NPU 與 I-cache 一定讀得到 CPU 寫入的資料。可用 `dcache_pro.v` 的參數 `WB_POST = 0` 關閉。
  - 軟體在 NPU 讀取 4 KB 以上的資料前，改用 `fence.i` 一次寫回整個 D-cache（`npu_hw.h` 的 `NPU_CLEAN_ALL_MIN`），不再逐條 `cbo.clean`。
  - `fence.i` 掃描整個 D-cache 時，寫回 dirty line 之後也把每一條 line 設為 invalid（`dcache_pro.v` 的 `CL_SCAN`）。NPU 要直接寫回 1 KB 以上的輸出時，用一次 `fence.i` 取代逐條 `cbo.inval`（`npu_hw.h` 的 `inval_for_wb` / `sync_for_npu`，開關 `NPU_WALK_INVAL`）。資料一定先寫回 DDR 才清掉，所以只影響速度，不影響程式看到的內容。
  - AXI 介面、AXI 設定、bridge、`build_SoC.tcl`、`.xdc`、mcycle 計數器都沒有更動。
- **I-cache 循序預取（`icache_stream.v`，新增）**：放在 I-cache 與原本的 AXI bridge 之間。I-cache miss 時，除了讀需要的那一條 line，也先讀後面 2～4 條放在 4 條 line 的緩衝區；CPU 接著往下執行時直接從緩衝區拿。
  - `fence.i` 會清空緩衝區，並丟掉還在路上的預取資料，所以不會執行到舊的指令。
  - 預取的位址不會超出 DDR；預取遇到 bus error 就丟掉，等 CPU 真的需要時再重讀一次。
  - 沿用既有的 I-cache AXI 介面，沒有新增 master，也沒有改位寬與設定。
- **NPU（`NPU.v`）**：`LOAD_X` 的 `rs2[30] = 1` 為非同步載入；VEC 可以在 a 還在載入時開始，每個元素等到它需要的資料寫進 X_mem 才送出（`fast_ops.h` 的 `NPU_VEC_STREAM`）。NPU 的 AXI 介面沒有改。
- **VEC 列總和取代 MEAN**：VEC 產生結果時，硬體同時把每列（輸出最後一維）的 int8 結果加總，存在 NPU 內（`READ_RSUM`）。LayerNorm 的兩個 MEAN 輸入正好是前一個 op（殘差 ADD、SQDIFF）的 VEC 輸出；只有在「MEAN 是緊接著的下一個 op、輸入就是那塊輸出、形狀相同、同一次推論」時才使用這些總和，否則照原本的方式計算（`fast_ops.h` 的 `NPU_VEC_ROWSUM`）。整數總和，結果逐位元相同。
- **LayerNorm 合併成一段 NPU 程式**（`fast_ops.h` 的 `LnChain`、`bert_plan.cc` 的 `LnAt` / `LnStart` / `LnStep`、`NPU.v` 的 VEC 種類 4，開關 `NPU_LN_FUSE`）：TFLM 的 LayerNorm 是 11 個 op（殘差 ADD、MEAN、SQUARED_DIFFERENCE、MEAN、ADD(eps)、RSQRT、MUL、MUL、MUL、SUB、ADD），現在由第一個 op 一次算完，後面 10 個 op 不再執行。
  - 殘差 ADD 的結果 x 留在 NPU 的 B_mem，不寫回記憶體；SQUARED_DIFFERENCE 直接用 B_mem 裡的 x；兩個 MEAN 用 VEC 的列總和，再由 CPU 查表。
  - 「第二個 MEAN → ADD(eps) → RSQRT」對 int8 輸入是一張 256 格的表，每列只查一次。
  - 最後 5 個 op（MUL、MUL、MUL、SUB、ADD）由 NPU 逐元素一次算完，結果用 AXI burst 寫回。
  - 每個中間值都照原本那個 op 的量化參數 requant 成 int8，所以結果逐位元相同。
  - 只有在「這 11 個 op 的接法、形狀、常數都符合，而且中間張量沒有別的 op 讀」時才這樣做，否則照原本的方式逐 op 計算。本模型的 17 個 LayerNorm 全部符合。
  - host 驗證版會把原本的 op 也真的跑一次，和 NPU 的結果逐位元比對（5 筆、fuzz、cmp 都相同）。
- **GATHER（token embedding）由 NPU 搬移**（`fast_ops.h` 的 `GatherRows`、`tflm_patches/.../kernels/gather.cc`）：每個 token 的 512 byte 由 NPU 讀進來再直接寫到輸出，內容不變。索引超出範圍、位址沒有對齊時照原本的 kernel 執行。
- **A 層的 P·V**：P 全部相同時只需要 V 的行總和。V 的 FC 在讀回 NPU 結果時順便累加行總和（`npu_gemm.cc`，`NPU_GEMM_COLSUM`），P·V 直接使用；只有在 `bert_plan` 確認該 FC 的輸出經過 RESHAPE → TRANSPOSE 成為單列 BatchMatMul 的 RHS、而且是同一次推論時才使用，否則照常讀 V。結果與完整計算逐位元相同。
- **省掉 attention 前後的 TRANSPOSE**（純軟體，`bert_plan.cc`、`npu_gemm.cc`）：
  - Q / K / V 的 FC 讀回 NPU 結果時，直接以 head-major 排列寫進後面 TRANSPOSE 的輸出 buffer，RESHAPE 與 TRANSPOSE 不再執行（`NPU_FC_TRANSPOSE`）。只有在依 planner 配好的位址確認「那塊記憶體上沒有其他仍要被讀的張量」時才這樣做，否則照原本的路徑。
  - P·V 的每個 head 讀回時，直接以 token-major（TRANSPOSE 之後的）排列寫在 BatchMatMul 自己的輸出 buffer；TRANSPOSE 只記一筆延遲複製，由後面的 RESHAPE 與 FC 直接讀這塊 buffer（`NPU_BMM_TRANSPOSE`）。
  - 寫入的位元組與原本 TRANSPOSE 的結果完全相同，只是少搬一次資料。
- **時脈 130 MHz（單一 clock domain，AXI4 Burst Writeback）**：只改 `Platform/sw/app/platform_config.h` 的 `PLATFORM_CLOCK_HZ`（助教同意以 5 MHz 為單位調整）。`build_SoC.tcl` 依這個值設定 clk_wiz，UART Lite 的頻率參數由 Block Design 自動傳下去；build 時 Vivado 會依新頻率改寫 `Platform/hw/srcs/sources_1/bd/MMIO/` 下的 `.bd`、`.xci`，這些不需要也沒有 commit。為了在 130 MHz 閉合時序並發揮 24-lane NPU 效能：
  - `NPU.v`：擴展至 **24 lanes（384 MAC/cycle）**、**256 KiB 統一 4-bank `X_mem`**（複用為 `B_mem`）、`vec-quad`（4 elem/cyc）、`ln-dual`、`smx-dual`、`Q·Kᵀ` chain LUT、硬體 `q_csum`、`sm_pad4`、**64-entry `vfifo`**、**AXI4 burst writeback（`<=16`-beat, 4 outstanding, 2D stride，寫回前由 CPU 以 `cbo.inval` 或 `fence.i` 維持一致性，未更動既有 AXI 介面/位寬設定）**、4-stage `npu_mul32_qph`、零比較器 RDBP、2-stage SMX max、`S_RC1A` BRAM 隔離與多組暫存器複製（`synth_1` Critical Warnings 歸零）。
  - `CPU` / 快取：D-cache 改為 4 KB（64-set）分散式 LUTRAM 並加入 **1-entry posted store-hit write buffer + 雙埠 `RAM64X1D` `SDPBRAMD`** 與 `LUT6` tag compare；I-cache 縮為 8 KB（128-set）並改為同步暫存輸出與 one-hot FSM；`SRTDivider.v` 改為精簡 1-bit/cycle iterative divider；posedge `Register.v` + WB bypass、5-stage `DSP_Multiplier.v`、融合 `ALU_src1/2_r` + 3-stage barrel shifter、`PipelineCtrl.v` 解耦 `mem_confirmed_hit_i`、`BTB.sv` distributed RAM + `LUT6` chunk compare、ID-stage `jalr_target_match` / `EX_is_jalr` 與 2-stage reset tree。
- **NPU AXI 讀取可以多筆在途**（`NPU.v` 的 loader）：不等前一個 burst 的資料收完就送出下一個 burst 的位址，資料依序回來。一般載入最多 2 筆，跳欄的短 burst 最多 8 筆。NPU 的 AXI 介面、位寬與 AXI 設定都沒有改（interconnect 不收時以 ARREADY 擋住）。
- **NPU 的 VEC READ / READ_RSUM** 在命令到的那一拍就回答（FIFO 有資料時），不再多等一個狀態。
- **GEMM 提早載入權重**（`npu_gemm.cc`，`NPU_W_PREFETCH`）：W 的兩個 bank 輪流使用，RUN(t) 之後就先發 LOAD_W(t+2)。
- **第 1、4 層 P·V 的補齊與轉置**（`softmax.h`、`batch_matmul.cc`、`batch_matmul.h`、`npu_gemm.cc`、`bert_plan.cc`，`NPU_PV_PAD`）：
  - P·V 的 K = 125 不是 8 的倍數，NPU 需要每列補到 128 byte。softmax 寫回 P 時，由 NPU 直接補上 −128（`NPU.v` 的 `sm_padm`）。−128 就是 P 的 zero point，代表機率 0，所以多出來的 3 欄對內積的貢獻是 0，結果逐位元相同。zero point 不是 −128 時程式會直接中止。
  - V 的轉置也交給 NPU：把 V 乘上單位矩陣，輸出的順序就是轉置後的順序（`npu_transpose_s8`）。
  - 只有在 softmax 的輸出唯一的讀者就是這個 BatchMatMul 時才這樣做。
- **FFN 第二個 FC 跳過全零的輸入欄**（`npu_gemm.cc` 的 `npu_gemm_skip_s8`、`bert_plan.cc` 的 `BuildSkipFcs`、`NPU.v` 的 ①b，開關 `NPU_FC_SKIP`）：
  - FFN 的第一個 FC 後面接 ReLU，輸出大部分等於 zero point（−128，代表實數 0）。如果輸入的第 k 欄在每一列都是 zero point，這一欄對每個輸出的貢獻 `W[n][k] × (X[m][k] − zp)` 都是 0，所以這一欄和它的權重都不需要讀，也不需要算。
  - 哪些欄是零，是每次推論時由 NPU 在寫出第一個 FC 的結果時逐一檢查實際數值得到的，不做任何猜測；留下的欄照原本的公式計算。所以對**任何輸入**，結果都和完整計算逐位元相同。零欄少於四分之一時，直接走原本的完整計算。
  - 需要的權重排列在 Prepare 建好（見上方 Prepare 表格）。
  - 板上 125 MHz 實測：5 筆由 70,353,703 降到 62,527,577 cycles（−11.1%）。
- **單列 P·V 的 requantize**：結果由 CPU 累加後，交給 NPU 做 requantize（`npu_requant_s8`），公式與 TFLM 相同。
- FC / BatchMatMul 的 NPU 呼叫除了 `reference/fully_connected.h`、`reference/batch_matmul.h`，也有一部分寫在 `tflm_patches` 的 `micro/kernels/batch_matmul.cc`。
- **自訂 `Platform/sw/project.mk`（已用 `git add -f` 放進 repo，請用這份編譯）**：模型、arena 等設定和助教的預設相同，只多一行把 Makefile 的 `COMMON_FLAGS` 換成原本的旗標加上 `-flto`，讓應用程式與 TFLM 的所有 object 都做 link-time optimization。只影響編譯器的最佳化，程式邏輯不變，5 筆結果相同。

## 成果（板上實測；70 MHz 以前為 65 MHz）

| 版本 | 每筆 cycles | 每筆時間 | 5 筆合計 |
|---|---|---|---|
| 原始 baseline（`2d52306`） | 3.19 × 10⁸ | 約 4.9 s | 約 24.5 s |
| 12/16（`ded87f2`） | 6.92～7.09 × 10⁷ | 約 1.07 s | 5.37 s |
| 12/17（overnight） | 5.77～5.93 × 10⁷ | 約 0.90 s | 4.50 s |
| 12/17（去掉 TRANSPOSE） | 5.32～5.48 × 10⁷ | 約 0.83 s | 4.16 s |
| 12/17（VEC 列總和） | 5.23～5.40 × 10⁷ | 約 0.82 s | 4.09 s |
| 12/17（查表移到 Prepare） | 4.98～5.03 × 10⁷ | 約 0.77 s | 3.85 s |
| 12/17（LayerNorm 在 NPU 上算） | 3.92～3.98 × 10⁷ | 約 0.61 s | 3.03 s |
| 12/17（70 MHz） | 3.94～4.01 × 10⁷ | 約 0.57 s | 2.84 s |
| 12/17（提早載入權重） | 3.77～3.83 × 10⁷ | 約 0.54 s | 2.71 s |
| 12/17（VEC READ 加快） | 3.68～3.74 × 10⁷ | 約 0.53 s | 2.64 s |
| 12/17（P·V 補齊、AXI 讀取 2 筆在途） | 3.41～3.47 × 10⁷ | 約 0.49 s | 2.46 s |
| 12/17（`-flto`） | 3.31～3.37 × 10⁷ | 約 0.48 s | 2.39 s |
| 12/18（softmax 倒數加快、TANH / RSQRT 查表） | 3.19～3.24 × 10⁷ | 約 0.46 s | 2.29 s |
| 12/18（MEAN 分桶索引） | 3.14～3.17 × 10⁷ | 約 0.45 s | 2.25 s |
| 12/18（`vec-dual` + `smx-fast`，70 MHz） | 2.97～3.02 × 10⁷ | 約 0.43 s | 2.13 s |
| 12/18（`fast-cfu` 直連 dispatch，70 MHz） | 2.90～2.95 × 10⁷ | 約 0.42 s | 2.08 s |
| 12/18（75 MHz，`a9b3a03`） | 2.95～3.00 × 10⁷ | 約 0.39 s | 1.97 s |
| 12/18（80 MHz，`7bb3780`） | 2.97～3.02 × 10⁷ | 約 0.37 s | 1.86 s |
| 12/18（85 MHz，`3093058`） | 2.99～3.04 × 10⁷ | 約 0.35 s | 1.76 s |
| 12/18（90 MHz，`228c905`，16-lane / 32 KB D-cache） | 3.01～3.05 × 10⁷ | 約 0.33 s | **1.67 s** |
| 12/22（115 MHz，`3cd0c61`，24-lane / Read-Only AXI） | 3.93～4.02 × 10⁷ | 約 0.34 s | 1.72 s |
| 12/23（130 MHz，`7e7ab43`，24-lane / AXI4 Burst WB） | 2.07～2.17 × 10⁷ | 約 0.16 s | 0.81 s |
| 12/23（125 MHz，`901d46b`，D-cache 一次清空 / I-cache 預取 / LayerNorm 合併 / NPU 做 GATHER 與轉置） | 1.40～1.41 × 10⁷ | 約 0.11 s | 0.56 s |
| **12/23（130 MHz，`a30d5a1`，再加上 FC 跳過全零欄）** | **1.20～1.31 × 10⁷** | **約 0.097 s** | **0.485 s** |

5 筆公開測資全部 PASS（**`63,077,392` cycles = `485 ms` @ `130 MHz`**，平均 `97 ms`/sample；較前一版 `807 ms` 加速 **`1.66×`**）。Timing（**130 MHz**）：**`WNS +0.110 ns`、`WHS +0.007 ns`、`WPWS +0.206 ns`，0 條違規**。整體資源：LUT `40,595 (64.03%)`、FF `41,137 (32.44%)`、BRAM `122/135 (90.37%)`、DSP `234/240 (97.50%)`。完整優化演進與 `135/140/150 MHz` Fmax 物理極限分析請見 [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md)。

## 系統架構

```
            ┌──────────── CUSTOM-0 指令 ────────────┐
            │                                         ▼
  RISC-V CPU (rv32im, 130 MHz)                 NPU（NPU.v, 130 MHz, AXI4 Burst WB）
  ├─ I-cache 8 KB（同步輸出, one-hot FSM）     ├─ GEMM 陣列：24 lanes × 2 rows（384 MAC/cycle）
  └─ D-cache 4 KB（LUTRAM, 2-way）             ├─ 256 KiB 統一 4-bank X_mem（複用為 B_mem）
       ├─ cbo.zero / cbo.clean / cbo.inval     ├─ W / C 雙緩衝 bank + 2-burst AXI read pipe
       ├─ 8-deep posted write-back             ├─ AXI4 burst WB（<=16-beat, 4 outst., 64-entry vfifo）
       └─ 1-entry posted store-hit buffer      ├─ QSTART（輸出 LUT + 硬體 q_csum）
            │                                  ├─ VEC quad-issue（4 elem/cyc）+ 列總和
            │                                  ├─ SMX（4× max / 2× sum, sm_pad4）
            │                                  └─ LayerNorm 尾段（dual-issue, 5 op 融合）
            │                                         │
            └────────── AXI ── DDR3 ── AXI ───────────┘
```

CPU 執行 TensorFlow Lite Micro 的直譯器，把 FC、BatchMatMul、element-wise、softmax、MEAN 這些重的運算交給 NPU。NPU 透過既有 AXI master 介面讀取 DDR 中的權重與 activation，並以 AXI4 burst writeback 直接寫回運算輸出。CPU 在 NPU 讀取前先用 `cbo.clean` / `fence.i` 寫回 dirty data，在 NPU 寫回前以 `cbo.inval`（小範圍）或 `fence.i`（1 KB 以上）清掉 D-cache 裡的舊資料，以維持一致性。

## 目錄

| 路徑 | 內容 |
|---|---|
| `Platform/hw/srcs/NPU.v` | NPU 本體 |
| `Platform/hw/srcs/sources_1/imports/` | CPU（改了 `dcache_pro.v`、`MEM.v`、`mmu.v`、`Backend_top.v` 等，新增 `icache_stream.v`） |
| `Platform/sw/project/npu_gemm.cc`、`npu_hw.h` | NPU 驅動：GEMM 分塊、雙緩衝排程、指令編碼 |
| `Platform/sw/project/fast_ops.h` | element-wise、softmax、MEAN、轉置等快速實作 |
| `Platform/sw/project/bert_plan.cc` | planner：分析模型圖，決定哪些計算可以省略 |
| `Platform/sw/tflm_patches/` | 改過的 TFLM 檔案，build 時覆蓋到 TFLM 原始碼上 |
| `host_sim/` | x86 逐位元驗證、NPU 單元測試（`tb/`）、Verilator 全系統模擬（`rtl_sim/`） |
| `OPTIMIZATIONS.md` | 從原始 repo 到最終 `130 MHz` AXI4 WB 版本的完整軟硬體優化與實測紀錄 |
| `HANDOFF.md` | 詳細的設計與開發紀錄 |

## 驗證

- **板上**：`make prog && make run`，5 筆公開測資全部 PASS。
- **x86 逐位元比對**：`host_sim` 以 `VERIFY=1` 編譯時，每個快速 kernel 的結果都和 TFLM 原始實作比對；並用隨機輸入（`cmp`、`fuzz`）比較「開啟省略」與「完整計算」的輸出。
- **NPU 單元測試**：`host_sim/tb/tb_npu.v`（iverilog）。
- **全系統 RTL 模擬**：`host_sim/rtl_sim`（Verilator），加上 `SIM_FILL`（開機時記憶體為隨機值）與 `SIM_WLAT=45`（DDR 寫入延遲）後，週期數與板子差約 1～10%。