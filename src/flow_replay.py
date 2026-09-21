from pathlib import Path
import time

import joblib
import pandas as pd


# 專案根目錄
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Frozen model 與測試資料
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_ids_final.joblib"
CSV_PATH = PROJECT_ROOT / "data" / "sample_input.csv"

# 每筆 Flow 之間的模擬間隔（秒）
REPLAY_INTERVAL = 1.0


def main():
    print("===== AI-IDS Flow Replay =====")
    print(f"Model : {MODEL_PATH}")
    print(f"Input : {CSV_PATH}")
    print(f"Replay Interval : {REPLAY_INTERVAL} second(s)")

    # 載入 Frozen IDS Model
    ids_pipeline = joblib.load(MODEL_PATH)

    preprocessor = ids_pipeline["preprocessor"]
    model = ids_pipeline["model"]
    feature_columns = ids_pipeline["feature_columns"]
    threshold = ids_pipeline["threshold"]

    print()
    print("Frozen IDS model loaded successfully.")
    print(f"Classification Threshold : {threshold}")
    print(f"Required Features        : {len(feature_columns)}")

    # 載入 Replay CSV
    input_data = pd.read_csv(CSV_PATH)

    print()
    print(f"Loaded Network Flows     : {len(input_data)}")
    print(f"CSV Columns              : {len(input_data.columns)}")

    # 驗證必要 Features
    missing_features = [
        feature
        for feature in feature_columns
        if feature not in input_data.columns
    ]

    if missing_features:
        print()
        print("ERROR: Required feature(s) are missing:")
        print(missing_features)
        return

    # 只保留模型需要的 42 Features，並維持正確順序
    replay_data = input_data[feature_columns].copy()

    print("Feature Schema Validation: PASSED")

    print()
    print("===== Starting Network Flow Replay =====")

    normal_count = 0
    attack_count = 0

    for index, row in replay_data.iterrows():
        # 保留 DataFrame 格式，交給已訓練的 Preprocessor
        flow_data = row.to_frame().T

        # 使用 Frozen Preprocessor
        processed_flow = preprocessor.transform(flow_data)

        # 取得 Attack Probability
        attack_probability = model.predict_proba(processed_flow)[0, 1]

        # 使用 Frozen Threshold 進行分類
        prediction = int(attack_probability >= threshold)

        if prediction == 1:
            result = "ATTACK"
            attack_count += 1
        else:
            result = "NORMAL"
            normal_count += 1

        print()
        print(f"[Flow #{index + 1}]")
        print(f"Attack Probability : {attack_probability:.4f}")
        print(f"Prediction         : {result}")
        print(
            f"Running Summary    : "
            f"Normal={normal_count}, Attack={attack_count}"
        )

        # 模擬下一筆 Network Flow 到達的時間間隔
        if index < len(replay_data) - 1:
            time.sleep(REPLAY_INTERVAL)

    print()
    print("===== Flow Replay Completed =====")
    print(f"Total Flows : {len(replay_data)}")
    print(f"Normal      : {normal_count}")
    print(f"Attack      : {attack_count}")


if __name__ == "__main__":
    main()