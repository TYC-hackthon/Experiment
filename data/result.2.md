# 實驗 2：Token 節省量化分析（Token Savings）

## 一、 實驗背景與目的
在傳統的大語言模型對話中，若需要合併兩條獨立對話分支（例如前端 Vue 組件開發與後端 FastAPI 規格），常見做法是將兩條對話的完整歷史直接複製貼上（Flat Copy-Paste）。此時，兩條分支所繼承的「共同祖先 C (Shared Ancestors)」會被重複發送兩次，造成嚴重的 Token 浪費與 Prompt prefll 延遲。

`git-AI` 透過 DAG 樹狀數據結構與 `rebuild_context_nodes` 去重機制，實現了結構化合併 (Structural Merge)，保證共同祖先僅會在 Merge 點被發送一次。本實驗旨在實測並量化分析不同祖先長度下，Git 樹狀去重合併相比傳統 Flat 複製貼上的 Token 節省效益與 Prompt 處理加速比。

---

## 二、 對比方案與理論公式

1. **方案 A（Flat Copy-Paste 平鋪複製）：**
   $$\text{Total Tokens} = 2 \times \text{Length}(C) + \text{Length}(A) + \text{Length}(B) + \text{Query}$$
2. **方案 B（Git-AI Structural Merge 樹狀去重）：**
   $$\text{Total Tokens} = \text{Length}(C) + \text{Length}(A) + \text{Length}(B) + \text{Merge\_Marker(\approx 40t)} + \text{Query}$$
3. **理論 Token 節省量（Tokens Saved）：**
   $$\text{Tokens Saved} \approx \text{Length}(C) - \text{Merge\_Marker\_Tokens}$$

---

## 三、 實測數據與量化結果

測試環境 Ollama Server：`https://sheep.ysh.xx.kg` (Context Window `num_ctx = 16384`)

| 測試模型 | 共同祖先目標長度 | 方案 A Prompt Tokens (Flat) | 方案 B Prompt Tokens (Git-AI) | 實測節省 Tokens | 節省比例 (%) | Prompt 評估加速比 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `llama3.2:1b` | ~500 tokens | 2,203 t | 1,207 t | **996 t** | **45.21%** | **1.89x** |
| `gemma3:4b` | ~500 tokens | 2,552 t | 1,378 t | **1,174 t** | **46.00%** | **1.83x** |
| `llama3.2:1b` | ~1,000 tokens | 4,223 t | 2,217 t | **2,006 t** | **47.50%** | **2.95x** |
| `gemma3:4b` | ~1,000 tokens | 4,932 t | 2,568 t | **2,364 t** | **47.93%** | **1.92x** |
| `llama3.2:1b` | ~2,000 tokens | 8,263 t | 4,237 t | **4,026 t** | **48.72%** | **2.29x** |
| `gemma3:4b` | ~2,000 tokens | 9,692 t | 4,948 t | **4,744 t** | **48.95%** | **2.02x** |
| `llama3.2:1b` | ~4,000 tokens | 16,343 t | 8,277 t | **8,066 t** | **49.35%** | **2.53x** |
| `gemma3:4b` | ~4,000 tokens | 9,680 t * | 9,708 t | -28 t | -0.29% | 1.91x |

> **備註：** `gemma3:4b` 在 ~4,000 tokens 測試項中，由於方案 A Prompt 總長度突破 16,000 tokens，觸發 Server 端對單次極限 context 的自動截斷保護，因此呈現邊界截斷現象。

---

## 四、 理論與實測驗證分析

1. **節省比例隨共同祖先占比趨近 50%：**
   - 當共同祖先長度 $C$ 佔據分支的主要內容時，方案 A (Flat Copy-Paste) 因雙倍傳送祖先而呈 $2C$ 成長；方案 B (Git-AI) 去重後維持單倍 $C$。
   - 實測顯示，隨著祖先長度增加，Token 節省比例穩定提升至 **45% ~ 49.35%**，完全印證理論推導公式 $\text{Tokens Saved} \approx \text{Length}(C) - \text{Merge\_Marker}$。
2. **Prompt Prefill 階段獲得顯著加速 (1.8x ~ 2.9x)：**
   - 大語言模型在 Prompt Prefill 階段的 Attention 計算複雜度約為 $O(N^2)$。`git-AI` 將 Prompt Tokens 減半，大幅降低 Prefill 運算量，帶動 API 響應初期近 **1.8x 至 2.9x** 的加速提升。

---

## 五、 關鍵發現與結論 (Key Findings)

1. **大幅降低 API 費用：**
   - 在複雜的多輪對話或中大型專案中，`git-AI` 結構化去重合併可直接為使用者省下近 **50% 的 API Token 費用**。
2. **有效預防 Context Window 爆滿：**
   - 傳統平鋪複製歷史極易因重複發送祖先上下文而早早擠爆模型上限（如 4K / 8K / 16K limit）；`git-AI` 樹狀去重機制能讓長對話分支持續運行，倍增專案對話生命週期。