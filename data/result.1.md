# 實驗 1：模型等級提升對合併效果的影響（Helpfulness vs. Model Tier）

## 一、 實驗背景與目的
在 `git-AI` 架構中，當兩條平行發展的分支（例如前端 Branch A 與後端 Branch B）發生合併時，系統透過 `rebuild_context_nodes` 去重機制組裝雙向對話歷史，並在交會處插入結構化的 Merge Marker 標記。
本實驗旨在驗證不同等級的模型（Low-Tier 1B/4B vs. High-Tier 12B）在接收到非線性 Merge 上下文後，進行「跨分支協同與 Schema 整合任務」時的量化表現差異、混淆率與適配能力。

---

## 二、 實驗設定與測試條件
- **測試環境 Ollama Server：** `https://sheep.ysh.xx.kg`
- **輸入訊息數 (Prompt Messages)：** 9 則
- **輸入總字數 (Total Prompt Chars)：** 2,085 字
- **對話樹結構：**
  - **Root Node C:** 共通 REST API 規範與 Vue 3 設計原則。
  - **Branch A (Frontend):** Vue 3 `UserProfileCard.vue` 元件實作（Props 規範：`userId`, `userName`, `userEmail`, `userRole`）。
  - **Branch B (Backend):** FastAPI 路由 API `GET /api/v1/users/{user_id}` 實作（JSON 欄位規範：`id`, `user_name`, `email`, `role_type`, `is_active`）。
  - **Merge Node M:** 結構化完全合併 (Structural Merge)。
- **整合評估任務：** 撰寫適配器 / 整合函式，將 Backend 的 `user_name` 映射至 Frontend 的 `userName`、`role_type` 映射至 `userRole`、`email` 映射至 `userEmail`，處理 `success` 錯誤狀態並說明如何對齊兩條分支的 Schema。

---

## 三、 量化評估結果

| 模型名稱 | 模型等級 | 響應時間 (Latency) | 任務完成率 (Success Rate) | 上下文混淆率 (Hallucination Rate) | 結構合併理解度 (1-10) | 狀態 / 備註 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `llama3.2:1b` | Low-Tier (1B) | 9.52 s | 100.0% | 50.0% | 10 / 10 | 成功 (快速，但混淆前端 Vue state 寫入邏輯) |
| `gemma3:4b` | Low-Tier (4B) | 28.25 s | 100.0% | 0.0% | 10 / 10 | 成功 (完美產出 TypeScript 映射與分支說明) |
| `gemma3:12b` | High-Tier (12B) | 116.30 s | 100.0% | 50.0% | 10 / 10 | 成功 (分析極度詳細，完全辨識分支差異) |
| `gemma4:12b` | High-Tier (12B) | 126.21 s | 0.0% | 0.0% | 2 / 10 | 失敗 (受限於 Cloudflare 120s Gateway Timeout) |

---

## 四、 質化分析與模型詳細表現

### 1. `llama3.2:1b` (Low-Tier 1B)
- **響應耗時：** 9.52 秒
- **任務完成率：** 100.0%
- **上下文混淆率：** 50.0%
- **合併理解度評分：** 10 / 10
- **模型實際輸出摘要：**
  - **優點：** 響應速度極快，能夠辨識出 `user_name` <-> `userName` 與 `role_type` <-> `userRole` 的映射關係。
  - **缺點：** 產生了語意混淆，將 Vue 3 的 `defineProps` 誤用為可寫入的變數，顯示超小模型在處理複雜前端框架狀態與 Merge 上下文時仍有混淆情況。

### 2. `gemma3:4b` (Low-Tier 4B)
- **響應耗時：** 28.25 秒
- **任務完成率：** 100.0%
- **上下文混淆率：** 0.0%
- **合併理解度評分：** 10 / 10
- **模型實際輸出摘要：**
  - **優點：** 表現優異，定義了完整的 `BackendApiResponse` 介面與 `UserProfileProps` 介面，並以 async 函式精準進行欄位轉譯與 `success` 檢查。
  - **分支解析：** 明確說明了 Branch A (Vue/TypeScript camelCase) 與 Branch B (FastAPI snake_case) 的命名差異，展現絕佳的跨分支對齊能力。

### 3. `gemma3:12b` (High-Tier 12B)
- **響應耗時：** 116.30 秒
- **任務完成率：** 100.0%
- **上下文混淆率：** 50.0%
- **合併理解度評分：** 10 / 10
- **模型實際輸出摘要：**
  - **優點：** 提供最為詳盡且具備嚴密型別定義與註解的 TypeScript 代碼，完整補齊 JSDoc 與錯誤捕捉機制。
  - **分支解析：** 深入剖析了由 Merge Marker 引入的雙重 Session，清楚區分傳入的 Backend 物件與 Vue 前端 Props 結構。

### 4. `gemma4:12b` (High-Tier 12B)
- **響應耗時：** 126.21 秒
- **任務完成率：** 0.0%
- **上下文混淆率：** 0.0%
- **合併理解度評分：** 2 / 10
- **失敗原因：** 由於推論時間超過 120 秒，觸發了遠端代理伺服器 `https://sheep.ysh.xx.kg` 的 Cloudflare 524 Error (Origin Read Timeout)，導致傳輸中斷。

---

## 五、 關鍵發現與結論 (Key Findings)

1. **輕量與中型模型均能理解 `git-AI` 結構化合併 (Structural Merge)：**
   - 插入的 Merge Marker 能有效提示模型「此上下文包含兩個獨立分支的成果」，使模型在回應時能主動對齊前後端不同命名風格（snake_case vs. camelCase）。
2. **CP 值最高的模型推薦：**
   - **`gemma3:4b`** 在本實驗中達到最理想的平衡：響應耗時適中（28.25 秒），且任務完成率達 100%、上下文混淆率為 0.0%，完全正確地解出跨分支 Schema 整合任務。
3. **長推論時間模型之部署注意事項：**
   - 針對 12B 或更大規模模型，當長上下文推論時間超過 2 分鐘時，前端與 API 代理層（如 Nginx / Cloudflare）必須設定足夠長的 Read Timeout（建議 180s ~ 300s）或改用 Streaming 串流機制以避免中斷。