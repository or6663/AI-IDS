# Day 6 — AI-IDS v1.0 Finalization

## 1. Day 6 目標

Day 6 不再擴張模型或新增大型功能，而是完成 AI-IDS v1.0 的最終整理、架構說明與驗收。

本日主要工作：

```text
System Architecture
        ↓
README Final Update
        ↓
Final Documentation
        ↓
Functional Verification
        ↓
AI-IDS v1.0 Finalization
```

目前系統定位為：

> Machine Learning-Based Network Intrusion Detection Prototype with Batch CSV Analysis and Near-real-time Network Flow Replay.

---

## 2. v1.0 系統架構

新增：

```text
results/system_architecture.png
```

架構圖將系統區分為：

1. 模型訓練階段
2. Frozen Model
3. Inference Pipeline
4. Streamlit Dashboard
5. Detection Output
6. v1.0 尚未實作的 Live Packet Pipeline

目前實際推論流程：

```text
42-Feature Network Flow
        ↓
Schema Validation
        ↓
Frozen Preprocessor
        ↓
192 Processed Features
        ↓
Frozen XGBoost
        ↓
Attack Probability
        ↓
Threshold = 0.45
        ↓
NORMAL / ATTACK
```

---

## 3. Training 與 Inference 分離

AI-IDS v1.0 將模型訓練與實際推論分離。

Training / Validation：

```text
UNSW-NB15 Training Set
        ↓
Train / Validation Split
        ↓
Train-only Preprocessor Fitting
        ↓
XGBoost Training
        ↓
Validation Threshold Selection
        ↓
Frozen Model Bundle
```

Inference：

```text
New Network Flow
        ↓
Load Frozen Model Bundle
        ↓
Schema Validation
        ↓
Saved Preprocessor
        ↓
Saved XGBoost
        ↓
Saved Threshold
        ↓
Prediction
```

因此 Dashboard、CSV inference 與 Flow Replay 都不需要重新訓練模型。

---

## 4. Frozen Model

Final Model Bundle：

```text
models/xgboost_ids_final.joblib
```

包含：

```text
Preprocessor
XGBoost Model
42 Feature Column Names
Classification Threshold = 0.45
```

v1.0 模型維持 Freeze。

除非發現 implementation bug，後續不再：

```text
修改 Threshold
修改 Hyperparameters
使用 Test Set 重新做模型決策
```

避免因為已知 Test Result 而反覆調整模型。

---

## 5. Final Model Evaluation

Final Model 在 UNSW-NB15 Official Testing Set、Threshold = 0.45 下：

| Metric | Result |
|---|---:|
| Accuracy | 85.83% |
| Attack Recall | 99.18% |
| Attack Precision | 79.92% |
| Attack F1 | 88.52% |
| FPR | 30.53% |
| FNR | 0.82% |
| ROC-AUC | 0.9847 |
| Average Precision (AP) | 0.9887 |

Confusion Matrix：

```text
                Predicted
               Normal   Attack

Actual Normal   25705    11295
Actual Attack     372    44960
```

目前模型的主要特性為高 Attack Recall，但 False Positive Rate 仍偏高。

因此未來模型改善方向為：

> Reduce False Positive Rate while maintaining high Attack Recall.

---

## 6. v1.0 Detection Modes

目前 Streamlit Dashboard 支援兩種模式。

### Batch CSV Analysis

```text
Upload CSV
    ↓
42-Feature Validation
    ↓
Batch Frozen Model Inference
    ↓
Summary / Alert
    ↓
Visualization
    ↓
Result Export
```

適合一次分析多筆已完成 feature extraction 的 Network Flow。

### Near-real-time Network Flow Replay

```text
Recorded Flow CSV
    ↓
42-Feature Validation
    ↓
Replay Interval
    ↓
Flow-by-Flow Inference
    ↓
Dynamic Metrics / Alert
    ↓
Detection History
```

Replay 使用真實的 Frozen Model inference，但資料抵達時間由程式模擬。

因此稱為：

```text
Near-real-time Network Flow Replay
```

而不是：

```text
Live Packet Capture
```

---

## 7. Inference Consistency

使用四筆 `sample_input.csv` 驗證：

| Flow | Attack Probability | Prediction |
|---:|---:|---|
| 1 | 0.8939 | ATTACK |
| 2 | 0.0010 | NORMAL |
| 3 | 0.9968 | ATTACK |
| 4 | 0.4755 | ATTACK |

三種 inference path：

```text
src/predict_csv.py
Batch Dashboard
src/flow_replay.py / Replay Dashboard
```

對相同 sample input 得到一致結果：

```text
Normal = 1
Attack = 3
Total  = 4
```

這表示各介面重複使用相同 Frozen Model Pipeline，而不是建立不同的 prediction logic。

---

## 8. Input Validation

模型需要 42 個原始 Network Flow Features。

Dashboard 會在 inference 前檢查必要欄位。

使用缺少 `dur` 的 41-feature CSV 測試時，系統能拒絕 inference 並指出 missing feature。

這可避免錯誤 schema 直接送入 Frozen Preprocessor。

---

## 9. 為什麼 v1.0 不宣稱完整 Real-time IDS

目前模型使用 UNSW-NB15 42-Feature Schema。

部分 features 具有 historical / contextual statistics 性質，例如：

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

完整 Live IDS 還需要：

```text
Network Interface
        ↓
Raw Packet Capture
        ↓
Bidirectional Flow Reconstruction
        ↓
Flow State Management
        ↓
Historical / Contextual Aggregation
        ↓
42-Feature Extraction
        ↓
Frozen IDS Model
```

如果直接以任意固定值代替無法取得的 features，可能造成模型輸入與訓練資料的 feature semantics 不一致。

因此 v1.0 保留此限制，不將 Flow Replay 包裝成真正的 Live Packet IDS。

---

## 10. README 最終整理

Day 6 更新 README，使 GitHub 首頁可以直接呈現：

```text
Project Goal
Dataset
Data Leakage Prevention
Model Comparison
Validation-based Threshold Selection
Final Test Metrics
Evaluation Visualizations
Error Analysis
Model Persistence
Model Freeze
System Architecture
CSV Inference
Batch Dashboard
Near-real-time Flow Replay
Project Structure
Installation
Execution
Limitations
Future Work
Development Status
```

README 同時加入 `system_architecture.png`，讓模型訓練、推論與 Dashboard 的關係可以快速理解。

---

## 11. v1.0 已完成範圍

AI-IDS v1.0 已完成：

```text
Dataset Exploration
Data Preprocessing
Logistic Regression Baseline
Random Forest
XGBoost
Model Comparison
Feature Importance
Train / Validation / Test Separation
Validation-based Threshold Selection
ROC / PR Evaluation
Confusion Matrix
FPR / FNR Analysis
FP / FN Error Analysis
Attack Category FN Analysis
Model Persistence
Model Freeze
External CSV Inference
42-Feature Schema Validation
Streamlit Dashboard
Batch CSV Analysis
Security Alert
Detection Visualization
CSV Result Export
CLI Flow Replay
Near-real-time Dashboard Replay
Dynamic Replay Metrics
Detection History
System Architecture
Technical Documentation
```

---

## 12. v1.0 未完成／刻意不納入範圍

以下不屬於目前 v1.0 已完成能力：

```text
Live Packet Capture
Bidirectional Flow Reconstruction
Real-time 42-Feature Extraction
Production Network Deployment
SOC Integration
Multi-class Attack Classification
```

這些項目需要額外的資料工程、網路流量處理與部署驗證，因此留待未來版本。

---

## 13. Future v2.0

未來模型方向：

```text
降低 False Positive Rate
維持高 Attack Recall
Feature Engineering
Feature Selection
XGBoost Explainability
Hyperparameter Tuning
Generalization Evaluation
Multi-class Classification
```

未來系統方向：

```text
Packet Capture
Flow Reconstruction
42-Feature Extraction
Live Detection
Latency / Throughput Evaluation
```

v2.0 的模型研究應建立新的實驗流程，不直接使用目前 Test Set 反覆調整 v1.0。

---

## 14. Day 1–Day 6 開發摘要

```text
Day 1
Dataset Exploration
Logistic Regression
Random Forest

Day 2
XGBoost
ROC-AUC / AP
Initial Threshold Analysis
CSV Inference

Day 3
Train / Validation / Test Pipeline
Formal Threshold Selection
Final Independent Test
Error Analysis
Model Freeze

Day 4
Streamlit Dashboard
Batch CSV Analysis
Schema Validation
Alerts / Visualization / Export

Day 5
CLI Flow Replay
Near-real-time Dashboard Replay
Dynamic Detection Monitoring

Day 6
System Architecture
README Finalization
Documentation
Final Verification
```

---

## 15. AI-IDS v1.0 Final Status

目前版本：

```text
AI-IDS v1.0
```

定位：

> Machine Learning-Based Network Intrusion Detection Prototype with Batch CSV Analysis and Near-real-time Network Flow Replay.

Final Model：

```text
XGBoost
42 Original Features
192 Processed Features
Threshold = 0.45
```

Final Test：

```text
Accuracy      = 85.83%
Attack Recall = 99.18%
FPR           = 30.53%
FNR           = 0.82%
ROC-AUC       = 0.9847
AP            = 0.9887
```

Day 6 完成後，v1.0 不再新增模型功能，後續工作以展示、複習與未來版本規劃為主。
