from functools import partial
import logging
from pathlib import Path
import time

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from xgboost import DMatrix
from xgboost.core import XGBoostError

from src.i18n import DEFAULT_LANGUAGE, LANGUAGES, feature_description, translate


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title=translate(
        st.session_state.get("language", DEFAULT_LANGUAGE),
        "AI Network Intrusion Detection System",
    ),
    page_icon="🛡️",
    layout="wide",
)


# ============================================================
# Model Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_ids_final.joblib"
HIGH_PRIORITY_SCORE = 0.80
BATCH_CHART_LIMIT = 200
LOGGER = logging.getLogger(__name__)



# ============================================================
# Load Frozen IDS Model
# ============================================================

@st.cache_resource
def load_ids_model():
    """Load the frozen IDS model bundle created during Day 3."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def validate_input_schema(input_data, feature_columns):
    """Return the required features missing from the uploaded CSV."""

    return [
        feature
        for feature in feature_columns
        if feature not in input_data.columns
    ]


def render_batch_evaluation(input_data, predictions, scores, threshold):
    """Evaluate this upload and return per-flow outcomes when labels are valid."""

    if "label" not in input_data.columns:
        return None

    labels = pd.to_numeric(input_data["label"], errors="coerce")
    invalid_count = int((~labels.isin([0, 1])).sum())
    st.subheader(t("Uploaded CSV Evaluation"))
    if invalid_count:
        st.warning(
            t(
                "Evaluation skipped: {count:,} label value(s) are missing or invalid. "
                "Each label must be 0 (Normal) or 1 (Attack).",
                count=invalid_count,
            )
        )
        return None

    labels = labels.astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    st.caption(
        t(
            "Compared all {count:,} CSV labels with predictions at the current threshold "
            "of {threshold:.2f}. See Model Evaluation for the recorded v1.0 research results.",
            count=len(labels),
            threshold=threshold,
        )
    )
    st.table(pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=[t("Actual Normal (0)"), t("Actual Attack (1)")],
        columns=[t("Predicted Normal (0)"), t("Predicted Attack (1)")],
    ))

    def percent(numerator, denominator):
        return f"{numerator / denominator:.2%}" if denominator else t("N/A")

    threshold_metrics = [
        (t("Accuracy"), percent(tn + tp, len(labels))),
        (t("Attack Recall"), percent(tp, tp + fn)),
        (t("Attack Precision"), percent(tp, tp + fp)),
        (t("Attack F1"), percent(2 * tp, 2 * tp + fp + fn)),
        (t("FPR"), percent(fp, fp + tn)),
        (t("FNR"), percent(fn, fn + tp)),
    ]
    st.table(pd.DataFrame(threshold_metrics, columns=[t("Metric"), t("Value")]).set_index(t("Metric")))

    # 只有同時具備兩類標籤時，才顯示以完整分數計算的排序指標。
    roc_auc = ap = t("N/A")
    if labels.nunique() == 2:
        roc_auc = f"{roc_auc_score(labels, scores):.4f}"
        ap = f"{average_precision_score(labels, scores):.4f}"
    roc_col, ap_col = st.columns(2)
    roc_col.metric(t("ROC-AUC"), roc_auc)
    ap_col.metric(t("Average Precision (AP)"), ap)

    # 以真實標籤與預測組合對應每列結果，維持 CSV 原順序。
    return (2 * labels + predictions).map({0: "TN", 1: "FP", 2: "FN", 3: "TP"})


def render_flow_explanation(model, preprocessor, processed_flow):
    """Show exact XGBoost contributions for one preprocessed flow."""

    feature_names = preprocessor.get_feature_names_out().tolist()
    booster = model.get_booster()
    if len(feature_names) != processed_flow.shape[1] or (
        booster.feature_names is not None and booster.feature_names != feature_names
    ):
        raise ValueError("Processed feature names do not match the model input.")

    # 保留稀疏矩陣及模型的缺值設定，並沿用推論時的樹範圍。
    matrix = DMatrix(
        processed_flow,
        feature_names=feature_names,
        missing=model.missing,
    )
    best_iteration = getattr(model, "best_iteration", None)
    iteration_range = (0, 0) if best_iteration is None else (0, best_iteration + 1)
    contributions = booster.predict(
        matrix,
        pred_contribs=True,
        iteration_range=iteration_range,
    )[0]

    # 最後一項是基準值，其餘各項依前處理器輸出順序對應特徵。
    bias = contributions[-1]
    explanation = pd.DataFrame({
        "Processed Feature": feature_names,
        "Contribution": contributions[:-1],
    }).sort_values("Contribution", key=lambda values: values.abs(), ascending=False)

    bias_col, margin_col = st.columns(2)
    bias_col.metric(t("Base Value"), f"{bias:.4f}")
    margin_col.metric(t("Raw Model Output"), f"{contributions.sum():.4f}")
    st.caption(
        t("Contributions are in log-odds. Positive values raise the attack score and negative values lower it. Base value plus contributions equals the raw output, which the logistic function maps to the attack score.")
    )

    top_features = explanation.head(10)
    chart = alt.Chart(top_features).mark_bar().encode(
        x=alt.X("Contribution:Q", title=t("Contribution (log-odds)")),
        y=alt.Y("Processed Feature:N", title=t("Processed Feature"), sort=top_features["Processed Feature"].tolist()),
        color=alt.condition(
            alt.datum.Contribution >= 0, alt.value("#C6583A"), alt.value("#287D94")
        ),
        tooltip=[
            alt.Tooltip("Processed Feature:N", title=t("Processed Feature")),
            alt.Tooltip("Contribution:Q", title=t("Contribution"), format=".6f"),
        ],
    ).properties(height=300)
    st.altair_chart(chart, width="stretch")
    st.dataframe(
        explanation,
        width="stretch",
        hide_index=True,
        column_config={
            "Processed Feature": t("Processed Feature"),
            "Contribution": st.column_config.NumberColumn(t("Contribution"), format="%.6f"),
        },
    )


def build_probability_chart(probability_data, threshold):
    """Create the attack-probability chart with the frozen threshold."""

    probability_chart = alt.Chart(
        probability_data
    ).mark_bar().encode(
        x=alt.X(
            "Flow:N",
            sort=None,
            title=t("Flow")
        ),
        y=alt.Y(
            "Attack Probability:Q",
            scale=alt.Scale(domain=[0, 1]),
            title=t("Attack Probability")
        ),
        tooltip=[
            alt.Tooltip("Flow:N", title=t("Flow")),
            alt.Tooltip(
                "Attack Probability:Q",
                title=t("Attack Probability"),
                format=".4f"
            ),
        ],
    )

    threshold_data = pd.DataFrame({
        "Threshold": [threshold],
        "Label": [t("Threshold = {threshold:.2f}", threshold=threshold)],
    })

    threshold_line = alt.Chart(
        threshold_data
    ).mark_rule(
        strokeDash=[6, 4]
    ).encode(
        y="Threshold:Q"
    )

    threshold_label = alt.Chart(
        threshold_data
    ).mark_text(
        align="left",
        baseline="bottom",
        dx=5,
        dy=-3
    ).encode(
        y="Threshold:Q",
        text="Label:N"
    )

    return (
        probability_chart
        + threshold_line
        + threshold_label
    ).properties(
        height=300
    )


# ============================================================
# Model Evaluation
# ============================================================

def request_replay():
    st.session_state["replay_requested"] = True


def clear_replay_snapshot():
    st.session_state.pop("replay_snapshot", None)


def render_replay_results(results, attack_count, threshold, metrics, chart, history):
    """Render live or completed replay rows using the active language."""

    processed_count = len(results)
    values = [
        ("Normal Flows", processed_count - attack_count),
        ("Attack Flows", attack_count),
        ("Processed Flows", processed_count),
        ("Attack Ratio", f"{attack_count / processed_count:.1%}"),
    ]
    for metric, (label, value) in zip(metrics, values):
        metric.metric(t(label), value)

    result_data = pd.DataFrame(results)
    probability_data = result_data[["Flow", "Attack Probability"]].copy()
    probability_data["Flow"] = probability_data["Flow"].map(
        lambda flow: t("Flow {flow}", flow=flow)
    )
    chart.altair_chart(build_probability_chart(probability_data, threshold), width="stretch")
    result_data["Prediction"] = result_data["Prediction"].map({
        "ATTACK": t("⚠️ ATTACK"),
        "NORMAL": t("✅ NORMAL"),
    })
    history.dataframe(
        result_data,
        width="stretch",
        hide_index=True,
        column_config={
            "Flow": t("Flow"),
            "Attack Probability": st.column_config.NumberColumn(t("Attack Probability"), format="%.4f"),
            "Prediction": t("Prediction"),
        },
    )


def render_model_evaluation():
    """Display the recorded v1.0 experiments from Day 1 through Day 3."""

    st.header(t("Model Evaluation"))
    st.info(
        t("These are fixed v1.0 research results. Custom thresholds apply only to the current Batch CSV Analysis or Flow Replay.")
    )

    st.subheader(t("Baseline Model Comparison"))
    st.caption(t("Initial experiments on the UNSW-NB15 official test set (Days 1–2)."))
    baseline_results = pd.DataFrame({
        "Model": [t("Logistic Regression"), t("Random Forest"), "XGBoost"],
        "Accuracy": ["80.97%", "87.10%", "87.26%"],
        "False Positives": [14419, 9963, 9896],
        "False Negatives": [1245, 659, 592],
    })
    st.dataframe(
        baseline_results, width="stretch", hide_index=True,
        column_config={name: t(name) for name in baseline_results.columns},
    )

    st.subheader(t("Frozen XGBoost Evaluation"))
    st.caption(
        t("Day 3 evaluation on 82,332 official UNSW-NB15 test flows at the validation-selected threshold of 0.45. The official test set was also used during earlier exploration.")
    )
    # 正式研究數值取自 Day 3 紀錄，與分析頁的自訂門檻無關。
    final_metrics = [
        (t("Accuracy"), "85.83%"),
        (t("Attack Recall"), "99.18%"),
        (t("False Positive Rate (FPR)"), "30.53%"),
        (t("False Negative Rate (FNR)"), "0.82%"),
        (t("ROC-AUC"), "0.9847"),
        (t("Average Precision (AP)"), "0.9887"),
    ]
    for column, (name, value) in zip(st.columns(3), final_metrics[:3]):
        column.metric(name, value)
    for column, (name, value) in zip(st.columns(3), final_metrics[3:]):
        column.metric(name, value)

    st.subheader(t("Experiment Charts"))
    charts = [
        ("confusion_matrix.png", "Official test set · Confusion matrix at 0.45"),
        ("roc_curve.png", "Official test set · ROC curve"),
        ("pr_curve.png", "Official test set · Precision–recall curve"),
        ("threshold_tradeoff.png", "Validation set · Threshold trade-off"),
    ]
    chart_columns = st.columns(2)
    for index, (filename, caption) in enumerate(charts):
        if language == "zh-TW":
            filename = filename.replace(".png", ".zh-TW.png")
        chart_path = PROJECT_ROOT / "results" / filename
        with chart_columns[index % 2]:
            if chart_path.is_file():
                st.image(str(chart_path), caption=t(caption), width="stretch")
            else:
                st.warning(t("Chart unavailable: {caption}", caption=t(caption)))


# ============================================================
# Dashboard Header
# ============================================================

# 元件鍵值同時用來在 session_state 保存語系代碼。
replay_requested = st.session_state.pop("replay_requested", False)
language = st.sidebar.selectbox(
    "語言 / Language",
    list(LANGUAGES),
    format_func=LANGUAGES.__getitem__,
    key="language",
    disabled=replay_requested,
)
t = partial(translate, language)
if replay_requested:
    st.sidebar.caption(t("Language can be changed after replay completes."))

st.title(f'🛡️ {t("AI Network Intrusion Detection System")}')

st.write(
    t("Machine Learning-Based Network Intrusion Detection Prototype")
)

st.markdown("---")

detection_mode = st.radio(
    t("Dashboard View"),
    [
        "Batch CSV Analysis",
        "Near-real-time Flow Replay",
        "Model Evaluation",
    ],
    horizontal=True,
    format_func=t,
    key="dashboard_view",
)

if detection_mode == "Model Evaluation":
    render_model_evaluation()
    st.stop()

st.caption(
    t("Flow Replay simulates network flows arriving over time from recorded CSV data. It is not live packet capture.")
)


# ============================================================
# Load Frozen Model
# ============================================================

try:
    ids_pipeline = load_ids_model()

    # 從模型包讀取正式研究使用的分類門檻
    frozen_threshold = float(ids_pipeline["threshold"])
    feature_columns = ids_pipeline["feature_columns"]
    preprocessor = ids_pipeline["preprocessor"]
    model = ids_pipeline["model"]

except Exception:
    LOGGER.exception("Failed to load IDS model")
    st.error(t("Could not load the IDS model. Check the local model file and dependencies."))
    st.stop()


st.success(t("Frozen IDS model loaded successfully."))

# ============================================================
# Detection Threshold Configuration (Day 7)
# ============================================================

with st.sidebar:

    st.header(t("⚙️ Detection Settings"))

    # 顯示正式研究所使用的門檻
    st.metric(
        t("Frozen Model Threshold"),
        f"{frozen_threshold:.2f}"
    )

    # 是否啟用自訂偵測門檻
    enable_custom_threshold = st.checkbox(
        t("Enable Custom Threshold"),
        value=False,
        help=t("Enable experimental threshold adjustment."),
        key="enable_custom_threshold"
    )

    if enable_custom_threshold:

        # 讓使用者自行調整分類門檻
        threshold = st.slider(
            t("Detection Threshold"),
            min_value=0.01,
            max_value=0.99,
            value=frozen_threshold,
            step=0.01,
            key="custom_threshold"
        )

        st.warning(
            t("Experimental mode: classification results may differ from the official evaluation.")
        )

    else:

        # 預設使用正式研究門檻
        threshold = frozen_threshold

        st.success(t("Using the frozen model threshold."))

    st.divider()

    st.caption(
        t("Lower threshold: generally higher recall, but more false positives.")
    )

    st.caption(
        t("Higher threshold: generally fewer false positives, but more missed attacks.")
    )

    st.info(
        t("Threshold adjustment does not retrain or modify the saved model.")
    )

col1, col2 = st.columns(2)

with col1:
    st.metric(
        t("Classification Threshold"),
        f"{threshold:.2f}"
    )

with col2:
    st.metric(
        t("Required Input Features"),
        len(feature_columns)
    )


# ============================================================
# Mode 1: Batch CSV Analysis
# ============================================================

if detection_mode == "Batch CSV Analysis":

    st.divider()
    st.header(t("Network Flow Analysis"))

    uploaded_file = st.file_uploader(
        t("Upload a network flow CSV file"),
        type=["csv"],
        help=t("CSV files only"),
        key="batch_csv",
    )

    if uploaded_file is not None:

        try:
            input_data = pd.read_csv(uploaded_file)

            st.write(t("Uploaded flows: {count:,}", count=len(input_data)))

            missing_features = validate_input_schema(
                input_data,
                feature_columns
            )

            if missing_features:
                st.error(
                    t("Invalid CSV: {count} required feature(s) are missing.", count=len(missing_features))
                )

                st.write(t("Missing features:"))
                st.write(missing_features)

            elif input_data.empty:
                st.error(t("Invalid CSV: no network flows to analyze."))
            else:
                st.success(
                    t("CSV schema validation passed. All 42 required features are available.")
                )

                model_input = input_data[feature_columns].copy()

                st.subheader(t("Input Data Preview"))
                st.dataframe(
                    model_input.head(10),
                    use_container_width=True,
                )

                # ========================================================
                # IDS Prediction
                # ========================================================

                processed_data = preprocessor.transform(model_input)

                attack_probabilities = model.predict_proba(
                    processed_data
                )[:, 1]

                predictions = (
                    attack_probabilities >= threshold
                ).astype(int)

                # ========================================================
                # Detection Summary
                # ========================================================

                total_flows = len(predictions)
                normal_flows = int((predictions == 0).sum())
                attack_flows = int((predictions == 1).sum())

                attack_ratio = (
                    attack_flows / total_flows * 100
                    if total_flows > 0
                    else 0
                )

                st.subheader(t("Detection Summary"))

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(t("Total Flows"), total_flows)

                with col2:
                    st.metric(t("Normal Flows"), normal_flows)

                with col3:
                    st.metric(t("Attack Flows"), attack_flows)

                with col4:
                    st.metric(
                        t("Attack Ratio"),
                        f"{attack_ratio:.1f}%"
                    )

                if attack_flows > 0:
                    st.warning(
                        t("⚠️ Security Alert: {count:,} suspicious flow(s) detected.", count=attack_flows)
                    )
                else:
                    st.success(
                        t("✅ No suspicious network flows detected.")
                    )

                evaluation_outcomes = render_batch_evaluation(
                    input_data, predictions, attack_probabilities, threshold
                )

                # ========================================================
                # Detection Distribution / Probability
                # ========================================================

                st.subheader(t("Detection Distribution"))

                distribution_data = pd.DataFrame({
                    "Traffic Type": ["Normal", "Attack"],
                    "Flows": [normal_flows, attack_flows],
                })

                distribution_data["Traffic Type"] = pd.Categorical(
                    distribution_data["Traffic Type"],
                    categories=["Normal", "Attack"],
                    ordered=True,
                )

                distribution_data = distribution_data.sort_values("Traffic Type")
                distribution_data["Traffic Type"] = distribution_data["Traffic Type"].map(t)

                chart_col, probability_col = st.columns([1, 1])

                with chart_col:
                    st.bar_chart(
                        distribution_data,
                        x="Traffic Type",
                        y="Flows",
                        x_label=t("Traffic Type"),
                        y_label=t("Flows"),
                        height=300,
                    )

                with probability_col:
                    st.markdown(f'#### {t("Attack Probability Overview")}')

                    chart_scores = attack_probabilities[:BATCH_CHART_LIMIT]
                    if len(chart_scores) < total_flows:
                        st.caption(
                            t(
                                "Chart shows the first {shown:,} of {total:,} flows. "
                                "Full results include all flows.",
                                shown=len(chart_scores),
                                total=total_flows,
                            )
                        )
                    probability_data = pd.DataFrame({
                        "Flow": [
                            t("Flow {flow}", flow=i)
                            for i in range(
                                1,
                                len(chart_scores) + 1
                            )
                        ],
                        "Attack Probability": chart_scores,
                    })

                    final_probability_chart = build_probability_chart(
                        probability_data,
                        threshold
                    )

                    st.altair_chart(
                        final_probability_chart,
                        use_container_width=True
                    )

                # ========================================================
                # Detection Results
                # ========================================================

                # 優先級沿用當前分類，並以原始分數判斷高優先級。
                suspicious = predictions == 1
                high_priority = suspicious & (
                    attack_probabilities >= HIGH_PRIORITY_SCORE
                )
                prediction_results = pd.DataFrame({
                    "Flow": range(1, len(model_input) + 1),
                    "Attack Probability": attack_probabilities,
                    "Prediction": [
                        "⚠️ ATTACK"
                        if prediction == 1
                        else "✅ NORMAL"
                        for prediction in predictions
                    ],
                })

                prediction_results["Alert Priority"] = "None"
                prediction_results.loc[suspicious, "Alert Priority"] = "Review"
                prediction_results.loc[high_priority, "Alert Priority"] = "High"
                if evaluation_outcomes is not None:
                    prediction_results["Evaluation Outcome"] = evaluation_outcomes

                st.subheader(t("Detection Results"))
                st.caption(
                    t(
                        "High priority: suspicious flows scoring at least {score:.2f}. "
                        "Priority guides review using the model score.",
                        score=HIGH_PRIORITY_SCORE,
                    )
                )

                filter_col, sort_col = st.columns(2)
                with filter_col:
                    traffic_filter = st.selectbox(
                        t("Traffic Filter"),
                        ["All", "Normal", "Suspicious", "High Priority"],
                        format_func=t,
                        key="batch_traffic_filter",
                    )
                with sort_col:
                    sort_order = st.selectbox(
                        t("Sort Results"),
                        ["Original", "Score: High to Low", "Score: Low to High"],
                        format_func=t,
                        key="batch_sort_order",
                    )

                # 篩選與排序只作用於結果表，Flow 保留原始 CSV 順序編號。
                traffic_masks = {
                    "Normal": ~suspicious,
                    "Suspicious": suspicious,
                    "High Priority": high_priority,
                }
                if evaluation_outcomes is not None:
                    outcome_filter = st.selectbox(
                        t("Evaluation Outcome Filter"),
                        ["All", "TP", "TN", "FP", "FN"],
                        format_func=t,
                        key="batch_outcome_filter",
                    )
                visible_results = prediction_results
                if traffic_filter in traffic_masks:
                    visible_results = visible_results.loc[
                        traffic_masks[traffic_filter]
                    ]
                if evaluation_outcomes is not None and outcome_filter != "All":
                    visible_results = visible_results.loc[
                        visible_results["Evaluation Outcome"] == outcome_filter
                    ]
                if sort_order != "Original":
                    visible_results = visible_results.sort_values(
                        "Attack Probability",
                        ascending=sort_order == "Score: Low to High",
                        kind="stable",
                    )

                st.caption(t("Showing {shown:,} of {total:,} flows.", shown=len(visible_results), total=total_flows))
                display_results = visible_results.copy()
                for column in ("Prediction", "Alert Priority", "Evaluation Outcome"):
                    if column in display_results:
                        display_results[column] = display_results[column].map(t)
                st.dataframe(
                    display_results,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        **{name: t(name) for name in display_results.columns},
                        "Attack Probability": st.column_config.NumberColumn(
                            t("Attack Probability"), format="%.4f"
                        ),
                    },
                )

                st.subheader(t("Flow Details"))
                selected_flow = st.selectbox(
                    t("Select a flow"),
                    options=visible_results["Flow"].tolist(),
                    index=None,
                    format_func=lambda flow: t("Flow {flow}", flow=flow),
                    placeholder=t("Select a flow from the results"),
                    disabled=visible_results.empty,
                    key="batch_selected_flow",
                )

                if selected_flow is not None:
                    # 用原始 Flow 編號查回完整結果與原始列，保留欄位順序供後續模型解釋使用。
                    position = selected_flow - 1
                    flow_result = prediction_results.iloc[position]
                    selected_model_input = model_input.iloc[[position]]

                    score_col, prediction_col, priority_col = st.columns(3)
                    score_col.metric(
                        t("Attack Probability"),
                        f"{flow_result['Attack Probability']:.4f}",
                    )
                    prediction_col.metric(t("Prediction"), t(flow_result["Prediction"]))
                    priority_col.metric(t("Alert Priority"), t(flow_result["Alert Priority"]))

                    # 顯示用的值轉為文字，讓數值和類別欄位可放在同一欄。
                    flow_features = pd.DataFrame({
                        t("Feature"): selected_model_input.columns,
                        t("Raw Value"): selected_model_input.iloc[0].map(str).to_numpy(),
                        t("Description"): [
                            feature_description(language, feature)
                            for feature in selected_model_input.columns
                        ],
                    })
                    st.dataframe(flow_features, width="stretch", hide_index=True)

                    if st.checkbox(t("Explain this prediction"), key="batch_explain_flow"):
                        st.subheader(t("Model Explanation"))
                        try:
                            # 直接取用 Batch 推論所用的同一筆轉換後資料。
                            render_flow_explanation(
                                model, preprocessor, processed_data[position:position + 1]
                            )
                        except (ValueError, XGBoostError):
                            LOGGER.exception("Flow explanation failed")
                            st.warning(t("An explanation could not be generated for this flow."))

                # ========================================================
                # Export Detection Results
                # ========================================================

                export_data = model_input.copy()

                export_data[
                    "Attack Probability"
                ] = attack_probabilities

                export_data["Prediction"] = [
                    "ATTACK"
                    if prediction == 1
                    else "NORMAL"
                    for prediction in predictions
                ]

                csv_output = export_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label=t("Download Detection Results"),
                    data=csv_output,
                    file_name="ids_detection_results.csv",
                    mime="text/csv",
                    key="batch_export",
                    on_click="ignore",
                )

        except pd.errors.EmptyDataError:
            st.error(t("Invalid CSV: no network flows to analyze."))
        except Exception:
            LOGGER.exception("Batch CSV analysis failed")
            st.error(t("Failed to read CSV or analyze its network flows."))


# ============================================================
# Mode 2: Near-real-time Flow Replay
# ============================================================

else:

    st.divider()
    st.header(t("Near-real-time Network Flow Replay"))

    st.info(
        t("This mode replays recorded network-flow rows over time. Each row is processed by the same frozen IDS model used for batch analysis. This is a replay demonstration, not live packet capture.")
    )

    if st.session_state.pop("replay_error", False):
        st.error(t("Failed to run flow replay. Check the CSV and try again."))

    replay_file = st.file_uploader(
        t("Upload a network flow CSV file for replay"),
        type=["csv"],
        help=t("CSV files only"),
        key="replay_csv",
        on_change=clear_replay_snapshot,
    )

    replay_interval = st.slider(
        t("Replay Interval (seconds)"),
        min_value=0.2,
        max_value=3.0,
        value=1.0,
        step=0.2,
        key="replay_interval",
    )

    if replay_file is not None:

        try:
            replay_input = pd.read_csv(replay_file)

            st.write(t("Loaded flows for replay: {count:,}", count=len(replay_input)))

            missing_features = validate_input_schema(
                replay_input,
                feature_columns
            )

            if missing_features:
                st.error(
                    t("Invalid CSV: {count} required feature(s) are missing.", count=len(missing_features))
                )

                st.write(t("Missing features:"))
                st.write(missing_features)

            elif replay_input.empty:
                st.error(t("Invalid CSV: no network flows to analyze."))
            else:
                st.success(
                    t("CSV schema validation passed. Replay is ready.")
                )

                replay_data = replay_input[
                    feature_columns
                ].copy()

                st.subheader(t("Replay Data Preview"))
                st.dataframe(
                    replay_data.head(10),
                    use_container_width=True,
                )

                st.button(
                    t("▶ Start Flow Replay"),
                    type="primary",
                    key="start_replay",
                    on_click=request_replay,
                )

                snapshot = st.session_state.get("replay_snapshot")
                if snapshot is not None and snapshot["threshold"] != threshold:
                    clear_replay_snapshot()
                    snapshot = None

                if replay_requested or snapshot is not None:
                    total_placeholder = st.empty()
                    alert_placeholder = st.empty()
                    metric_slots = [column.empty() for column in st.columns(4)]
                    st.subheader(t("Live Attack Probability"))
                    probability_placeholder = st.empty()
                    st.subheader(t("Detection History"))
                    history_placeholder = st.empty()

                    total_flows = len(replay_data)
                    if replay_requested:
                        clear_replay_snapshot()
                        replay_results = []
                        attack_count = 0
                        for position, (_, row) in enumerate(replay_data.iterrows(), start=1):
                            flow_data = row.to_frame().T
                            processed_flow = preprocessor.transform(flow_data)
                            attack_probability = model.predict_proba(processed_flow)[0, 1]
                            suspicious = attack_probability >= threshold
                            attack_count += int(suspicious)
                            replay_results.append({
                                "Flow": position,
                                "Attack Probability": attack_probability,
                                "Prediction": "ATTACK" if suspicious else "NORMAL",
                            })
                            total_placeholder.progress(
                                position / total_flows,
                                text=t("Processing Flow {position:,} / {total:,}",
                                       position=position, total=total_flows),
                            )
                            alert_message = (
                                "⚠️ Security Alert: Flow #{position} classified as suspicious "
                                "(probability {score:.4f})."
                                if suspicious else
                                "✅ Flow #{position} classified as normal (probability {score:.4f})."
                            )
                            alert = alert_placeholder.warning if suspicious else alert_placeholder.success
                            alert(t(alert_message, position=position, score=attack_probability))
                            render_replay_results(
                                replay_results, attack_count, threshold, metric_slots,
                                probability_placeholder, history_placeholder,
                            )
                            if position < total_flows:
                                time.sleep(replay_interval)

                        # 只在整輪重播完成後儲存快照。重新渲染解除語言選單鎖定。
                        st.session_state["replay_snapshot"] = {
                            "threshold": threshold,
                            "results": replay_results,
                            "attack_count": attack_count,
                        }
                        st.rerun()

                    replay_results = snapshot["results"]
                    attack_count = snapshot["attack_count"]
                    render_replay_results(
                        replay_results, attack_count, threshold, metric_slots,
                        probability_placeholder, history_placeholder,
                    )
                    total_placeholder.success(
                        t("Replay completed: {count:,} flow(s) processed.", count=len(replay_results))
                    )
                    if attack_count:
                        alert_placeholder.warning(t(
                            "⚠️ Replay Summary: {count:,} suspicious flow(s) detected out of {total:,}.",
                            count=attack_count,
                            total=len(replay_results),
                        ))
                    else:
                        alert_placeholder.success(t("✅ Replay Summary: No suspicious network flows detected."))

        except pd.errors.EmptyDataError:
            st.error(t("Invalid CSV: no network flows to analyze."))
        except Exception:
            LOGGER.exception("Flow replay failed")
            st.error(t("Failed to run flow replay. Check the CSV and try again."))
            if replay_requested:
                st.session_state["replay_error"] = True
                st.rerun()
