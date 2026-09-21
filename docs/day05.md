# Day 5 — Near-real-time Network Flow Replay

## 1. Day 5 目標

Day 5 的目標是讓 Day 4 的 CSV-based IDS Prototype 更接近實際網路流量持續進入 IDS 的使用情境。

Day 4 已完成：

```text
Network Flow CSV
        ↓
42-Feature Schema Validation
        ↓
Frozen Preprocessor
        ↓
Frozen XGBoost
        ↓
Attack Probability
        ↓
Threshold = 0.45
        ↓
NORMAL / ATTACK
        ↓
Dashboard
```

但 Day 4 採用 Batch Analysis，一次分析整份 CSV。

Day 5 因此新增：

```text
Recorded Network Flow
        ↓
Flow Replay
        ↓
逐筆送入 Frozen IDS Model
        ↓
Near-real-time Detection
        ↓
Dashboard Dynamic Update
```

本日不重新訓練模型，也不修改已 Freeze 的 XGBoost、Preprocessor 或 Classification Threshold。

---

## 2. 為什麼沒有直接實作完整 Live Packet IDS

目前 Final Model 使用 UNSW-NB15 的 42 個 Network Flow Features。

其中部分 features 可以從單一 flow 的 packet / byte 統計取得，例如：

```text
dur
spkts
dpkts
sbytes
dbytes
sttl
dttl
```

但模型同時依賴多個具有 flow history / contextual statistics 性質的 features，例如：

```text
ct_state_ttl
ct_srv_src
ct_dst_ltm
ct_src_dport_ltm
ct_dst_sport_ltm
ct_dst_src_ltm
ct_src_ltm
ct_srv_dst
```

這些資料並不是擷取單一 packet 後就能直接取得。

完整 live pipeline 需要額外實作：

```text
Network Interface
        ↓
Raw Packet Capture
        ↓
Bidirectional Flow Reconstruction
        ↓
Flow State / Timing Statistics
        ↓
Historical / Contextual Statistics
        ↓
42 UNSW-NB15-Compatible Features
        ↓
Frozen IDS Model
```

若在無法可靠重建相同 feature semantics 的情況下，以固定值或任意近似值代替缺少 features，模型輸入分布可能與訓練資料不同，也會降低 detection result 的可信度。

因此 v1.0 不將不完整的 packet-to-feature pipeline 宣稱為真正的 Real-time IDS。

Day 5 改採：

> Near-real-time Network Flow Replay

使用已符合 42-Feature Schema 的 recorded flow records，模擬 network flows 隨時間逐筆抵達 IDS。

---

## 3. Day 5 Branch

Day 5 開發建立獨立 Git branch：

```text
day5-flow-replay
```

目的為保留 Day 4 `main` branch 的穩定版本，在 Flow Replay 功能驗證完成前不直接修改正式主線。

---

## 4. CLI Flow Replay

新增：

```text
src/flow_replay.py
```

CLI Replay 使用：

```text
models/xgboost_ids_final.joblib
data/sample_input.csv
```

Replay interval：

```text
1.0 second
```

程式先載入 Frozen Model Bundle：

```text
preprocessor
model
feature_columns
threshold
```

驗證結果：

```text
Classification Threshold : 0.45
Required Features        : 42

Loaded Network Flows     : 4
CSV Columns              : 42
Feature Schema Validation: PASSED
```

---

## 5. Flow-by-Flow Inference

與 Batch Analysis 一次處理所有 rows 不同，Flow Replay 將每一筆 row 個別送入模型：

```text
Flow #1
   ↓
Frozen Preprocessor
   ↓
Frozen XGBoost
   ↓
Attack Probability
   ↓
Threshold 0.45
   ↓
Prediction
   ↓
Wait 1 second
   ↓
Flow #2
   ↓
...
```

每筆 flow 仍使用相同的 Frozen Model，不建立新的模型，也不改變 Threshold。

---

## 6. CLI Replay 測試結果

使用四筆 `sample_input.csv`：

```text
[Flow #1]
Attack Probability : 0.8939
Prediction         : ATTACK
Running Summary    : Normal=0, Attack=1

[Flow #2]
Attack Probability : 0.0010
Prediction         : NORMAL
Running Summary    : Normal=1, Attack=1

[Flow #3]
Attack Probability : 0.9968
Prediction         : ATTACK
Running Summary    : Normal=1, Attack=2

[Flow #4]
Attack Probability : 0.4755
Prediction         : ATTACK
Running Summary    : Normal=1, Attack=3
```

Final Summary：

```text
Total Flows : 4
Normal      : 1
Attack      : 3
```

結果與既有 Batch CSV inference 一致。

---

## 7. Dashboard 雙模式

Day 5 將 Streamlit Dashboard 重構為兩種 Detection Modes：

```text
AI Network Intrusion Detection System
        │
        ├── Batch CSV Analysis
        │
        └── Near-real-time Flow Replay
```

### Batch CSV Analysis

保留 Day 4 已完成的功能：

```text
Upload CSV
    ↓
Schema Validation
    ↓
Batch Inference
    ↓
Summary / Alert
    ↓
Visualization
    ↓
Detection Results
    ↓
CSV Export
```

Day 5 重構後重新測試 Batch Mode，四筆 sample input 結果仍為：

```text
Total Flows  = 4
Normal Flows = 1
Attack Flows = 3
Attack Ratio = 75.0%
```

表示新增 Replay Mode 沒有破壞原有 Day 4 功能。

---

## 8. Near-real-time Flow Replay Dashboard

Replay Mode 提供：

```text
CSV Upload
42-Feature Schema Validation
Replay Interval Control
Start Flow Replay
Dynamic Detection Metrics
Security Alert
Live Attack Probability
Threshold Visualization
Detection History
```

使用者上傳符合 schema 的 CSV 後，可以設定：

```text
Replay Interval
```

測試使用：

```text
1.0 second
```

按下：

```text
Start Flow Replay
```

後，flows 依序送入 Frozen IDS Model。

---

## 9. Dynamic Detection Metrics

Replay 過程會持續更新：

```text
Normal Flows
Attack Flows
Processed Flows
Attack Ratio
```

四筆 sample input 完成後：

```text
Normal Flows    : 1
Attack Flows    : 3
Processed Flows : 4
Attack Ratio    : 75.0%
```

並顯示：

```text
Replay completed: 4 flow(s) processed.
```

---

## 10. Replay Security Alert

每筆 flow 完成 classification 後，Dashboard 會根據最新 prediction 更新 Alert。

Attack flow 會顯示 suspicious-flow warning，Normal flow 則顯示 normal classification。

Replay 完成後顯示 summary：

```text
Replay Summary:
3 suspicious flow(s) detected out of 4.
```

此處使用 `suspicious flow`，避免將模型 prediction 描述成已證實的真實網路攻擊。

---

## 11. Live Attack Probability

Replay Dashboard 使用 Altair 顯示目前已處理 flows 的 Attack Probability。

Threshold：

```text
0.45
```

同時以水平虛線顯示。

四筆完成後：

| Flow | Attack Probability | Prediction |
|---:|---:|---|
| 1 | 0.8939 | ATTACK |
| 2 | 0.0010 | NORMAL |
| 3 | 0.9968 | ATTACK |
| 4 | 0.4755 | ATTACK |

因此 Flow 4 雖然接近 Threshold，但：

```text
0.4755 >= 0.45
```

仍分類為 ATTACK。

---

## 12. Detection History

Replay Mode 會保留目前已處理的 flow detection history。

每筆包含：

```text
Flow
Attack Probability
Prediction
```

因此在 Replay 過程中可以觀察 Detection History 隨著新 flow 抵達逐步增加。

---

## 13. 三種 Inference 路徑一致性

截至 Day 5，同一個 Frozen IDS Model 已透過三種方式驗證：

```text
CLI CSV Inference
        │
        ├──────────────┐
        │              │
Batch Dashboard        │
        │              │
        └──────────────┤
                       ↓
Near-real-time Replay
                       ↓
             Frozen Preprocessor
                       ↓
                Frozen XGBoost
                       ↓
              Threshold = 0.45
```

四筆 sample input 在三條 inference path 中得到一致結果：

```text
Flow #1 → 0.8939 → ATTACK
Flow #2 → 0.0010 → NORMAL
Flow #3 → 0.9968 → ATTACK
Flow #4 → 0.4755 → ATTACK
```

這表示 Replay 功能沒有建立另一套 prediction logic，而是重複使用同一套 Frozen inference pipeline。

---

## 14. Model Freeze 維持不變

Day 5 沒有修改：

```text
XGBoost Hyperparameters
Training Data
Validation Strategy
Test Set
Classification Threshold
Frozen Preprocessor
```

正式模型仍為：

```text
Model          : XGBoost
Threshold      : 0.45
Accuracy       : 85.83%
Attack Recall  : 99.18%
FPR            : 30.53%
FNR            : 0.82%
ROC-AUC        : 0.9847
AP             : 0.9887
```

以上 metrics 仍代表 Final Model 在 UNSW-NB15 Official Testing Set、Threshold = 0.45 下的結果。

---

## 15. Day 5 系統定位

Day 5 完成後，目前 v1.0 可描述為：

> Machine Learning-Based Network Intrusion Detection Prototype with Batch CSV Analysis and Near-real-time Network Flow Replay.

目前可以：

```text
Prepared 42-Feature Network Flow
        ↓
Frozen AI-IDS
        ↓
Batch Detection
or
Near-real-time Flow Replay
        ↓
Dashboard / Alert / Visualization
```

目前不能描述為：

```text
Complete Live Packet-Based IDS
```

因為仍缺少：

```text
Live Packet Capture
Flow Reconstruction
UNSW-NB15-Compatible 42-Feature Extraction
```

---

## 16. Day 5 結論

Day 5 成功在不修改 Frozen Model 的情況下，新增 Network Flow Replay pipeline。

CLI Replay 已驗證 network-flow rows 可以依時間間隔逐筆送入模型。

Streamlit Dashboard 也從單一 Batch CSV Analysis 擴充為：

```text
Batch CSV Analysis
+
Near-real-time Flow Replay
```

Replay 過程可以動態顯示：

```text
Processed Flow Count
Normal / Attack Count
Attack Ratio
Security Alert
Attack Probability
Threshold
Detection History
```

因此系統展示方式已從單純的靜態 CSV 分析，進一步擴充為模擬持續 network-flow detection 的互動式 IDS Prototype。

---

## 17. Day 6 預計方向

Day 6 將進行 AI-IDS v1.0 最終整理：

```text
Architecture Diagram
        ↓
README Final Update
        ↓
Day 6 Development Log
        ↓
Demo / Presentation Flow
        ↓
Local-only Project Review Notes
        ↓
Final Functional Verification
        ↓
AI-IDS v1.0 Freeze
```

Day 6 不再擴張 Model Scope，主要目標為完成展示、文件、架構說明與最終驗收。
