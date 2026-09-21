from pathlib import Path
import time

import altair as alt
import joblib
import pandas as pd
import streamlit as st


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="AI Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide",
)


# ============================================================
# Model Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_ids_final.joblib"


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


def build_probability_chart(probability_data, threshold):
    """Create the attack-probability chart with the frozen threshold."""

    probability_chart = alt.Chart(
        probability_data
    ).mark_bar().encode(
        x=alt.X(
            "Flow:N",
            sort=None,
            title="Flow"
        ),
        y=alt.Y(
            "Attack Probability:Q",
            scale=alt.Scale(domain=[0, 1]),
            title="Attack Probability"
        ),
        tooltip=[
            "Flow:N",
            alt.Tooltip(
                "Attack Probability:Q",
                format=".4f"
            ),
        ],
    )

    threshold_data = pd.DataFrame({
        "Threshold": [threshold],
        "Label": [f"Threshold = {threshold:.2f}"],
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
# Dashboard Header
# ============================================================

st.title("🛡️ AI Network Intrusion Detection System")

st.write(
    "Machine Learning-Based Network Intrusion Detection Prototype"
)

st.markdown("---")

detection_mode = st.radio(
    "Detection Mode",
    [
        "Batch CSV Analysis",
        "Near-real-time Flow Replay",
    ],
    horizontal=True,
)

st.caption(
    "Flow Replay simulates network flows arriving over time "
    "from recorded CSV data. It is not live packet capture."
)


# ============================================================
# Load Frozen Model
# ============================================================

try:
    ids_pipeline = load_ids_model()

    threshold = ids_pipeline["threshold"]
    feature_columns = ids_pipeline["feature_columns"]
    preprocessor = ids_pipeline["preprocessor"]
    model = ids_pipeline["model"]

except Exception as error:
    st.error(f"Failed to load IDS model: {error}")
    st.stop()


st.success("Frozen IDS model loaded successfully.")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Classification Threshold",
        f"{threshold:.2f}"
    )

with col2:
    st.metric(
        "Required Input Features",
        len(feature_columns)
    )


# ============================================================
# Mode 1: Batch CSV Analysis
# ============================================================

if detection_mode == "Batch CSV Analysis":

    st.divider()
    st.header("Network Flow Analysis")

    uploaded_file = st.file_uploader(
        "Upload a network flow CSV file",
        type=["csv"],
        key="batch_csv",
    )

    if uploaded_file is not None:

        try:
            input_data = pd.read_csv(uploaded_file)

            st.write(f"Uploaded flows: {len(input_data)}")

            missing_features = validate_input_schema(
                input_data,
                feature_columns
            )

            if missing_features:
                st.error(
                    f"Invalid CSV: {len(missing_features)} required "
                    "feature(s) are missing."
                )

                st.write("Missing features:")
                st.write(missing_features)

            else:
                st.success(
                    "CSV schema validation passed. "
                    "All 42 required features are available."
                )

                model_input = input_data[feature_columns].copy()

                st.subheader("Input Data Preview")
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

                st.subheader("Detection Summary")

                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Flows", total_flows)

                with col2:
                    st.metric("Normal Flows", normal_flows)

                with col3:
                    st.metric("Attack Flows", attack_flows)

                with col4:
                    st.metric(
                        "Attack Ratio",
                        f"{attack_ratio:.1f}%"
                    )

                if attack_flows > 0:
                    st.warning(
                        f"⚠️ Security Alert: "
                        f"{attack_flows} suspicious flow(s) detected."
                    )
                else:
                    st.success(
                        "✅ No suspicious network flows detected."
                    )

                # ========================================================
                # Detection Distribution / Probability
                # ========================================================

                st.subheader("Detection Distribution")

                distribution_data = pd.DataFrame({
                    "Traffic Type": ["Normal", "Attack"],
                    "Flows": [normal_flows, attack_flows],
                })

                distribution_data["Traffic Type"] = pd.Categorical(
                    distribution_data["Traffic Type"],
                    categories=["Normal", "Attack"],
                    ordered=True,
                )

                distribution_data = distribution_data.sort_values(
                    "Traffic Type"
                )

                chart_col, probability_col = st.columns([1, 1])

                with chart_col:
                    st.bar_chart(
                        distribution_data,
                        x="Traffic Type",
                        y="Flows",
                        height=300,
                    )

                with probability_col:
                    st.markdown("#### Attack Probability Overview")

                    probability_data = pd.DataFrame({
                        "Flow": [
                            f"Flow {i}"
                            for i in range(
                                1,
                                len(attack_probabilities) + 1
                            )
                        ],
                        "Attack Probability": attack_probabilities,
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

                prediction_results["Attack Probability"] = (
                    prediction_results[
                        "Attack Probability"
                    ].round(4)
                )

                st.subheader("Detection Results")

                st.dataframe(
                    prediction_results,
                    use_container_width=True,
                    hide_index=True,
                )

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
                    label="Download Detection Results",
                    data=csv_output,
                    file_name="ids_detection_results.csv",
                    mime="text/csv",
                )

        except Exception as error:
            st.error(f"Failed to read CSV: {error}")


# ============================================================
# Mode 2: Near-real-time Flow Replay
# ============================================================

else:

    st.divider()
    st.header("Near-real-time Network Flow Replay")

    st.info(
        "This mode replays recorded network-flow rows over time. "
        "Each row is processed by the same frozen IDS model used "
        "for batch analysis. This is a replay demonstration, "
        "not live packet capture."
    )

    replay_file = st.file_uploader(
        "Upload a network flow CSV file for replay",
        type=["csv"],
        key="replay_csv",
    )

    replay_interval = st.slider(
        "Replay Interval (seconds)",
        min_value=0.2,
        max_value=3.0,
        value=1.0,
        step=0.2,
    )

    if replay_file is not None:

        try:
            replay_input = pd.read_csv(replay_file)

            st.write(f"Loaded flows for replay: {len(replay_input)}")

            missing_features = validate_input_schema(
                replay_input,
                feature_columns
            )

            if missing_features:
                st.error(
                    f"Invalid CSV: {len(missing_features)} required "
                    "feature(s) are missing."
                )

                st.write("Missing features:")
                st.write(missing_features)

            else:
                st.success(
                    "CSV schema validation passed. "
                    "Replay is ready."
                )

                replay_data = replay_input[
                    feature_columns
                ].copy()

                st.subheader("Replay Data Preview")
                st.dataframe(
                    replay_data.head(10),
                    use_container_width=True,
                )

                if st.button(
                    "▶ Start Flow Replay",
                    type="primary",
                ):

                    total_placeholder = st.empty()
                    alert_placeholder = st.empty()

                    metric_col1, metric_col2, metric_col3, metric_col4 = (
                        st.columns(4)
                    )

                    normal_metric = metric_col1.empty()
                    attack_metric = metric_col2.empty()
                    processed_metric = metric_col3.empty()
                    ratio_metric = metric_col4.empty()

                    st.subheader("Live Attack Probability")
                    probability_placeholder = st.empty()

                    st.subheader("Detection History")
                    history_placeholder = st.empty()

                    normal_count = 0
                    attack_count = 0
                    replay_results = []

                    total_flows = len(replay_data)

                    for position, (_, row) in enumerate(
                        replay_data.iterrows(),
                        start=1,
                    ):
                        flow_data = row.to_frame().T

                        processed_flow = preprocessor.transform(
                            flow_data
                        )

                        attack_probability = model.predict_proba(
                            processed_flow
                        )[0, 1]

                        prediction = int(
                            attack_probability >= threshold
                        )

                        if prediction == 1:
                            prediction_label = "ATTACK"
                            attack_count += 1
                        else:
                            prediction_label = "NORMAL"
                            normal_count += 1

                        replay_results.append({
                            "Flow": position,
                            "Attack Probability": attack_probability,
                            "Prediction": prediction_label,
                        })

                        processed_count = position

                        attack_ratio = (
                            attack_count
                            / processed_count
                            * 100
                        )

                        total_placeholder.progress(
                            processed_count / total_flows,
                            text=(
                                f"Processing Flow "
                                f"{processed_count} / {total_flows}"
                            ),
                        )

                        normal_metric.metric(
                            "Normal Flows",
                            normal_count
                        )

                        attack_metric.metric(
                            "Attack Flows",
                            attack_count
                        )

                        processed_metric.metric(
                            "Processed Flows",
                            processed_count
                        )

                        ratio_metric.metric(
                            "Attack Ratio",
                            f"{attack_ratio:.1f}%"
                        )

                        if prediction == 1:
                            alert_placeholder.warning(
                                f"⚠️ Security Alert: Flow "
                                f"#{position} classified as suspicious "
                                f"(probability "
                                f"{attack_probability:.4f})."
                            )
                        else:
                            alert_placeholder.success(
                                f"✅ Flow #{position} classified "
                                f"as normal "
                                f"(probability "
                                f"{attack_probability:.4f})."
                            )

                        current_results = pd.DataFrame(
                            replay_results
                        )

                        probability_data = current_results[
                            [
                                "Flow",
                                "Attack Probability",
                            ]
                        ].copy()

                        probability_data["Flow"] = (
                            "Flow "
                            + probability_data[
                                "Flow"
                            ].astype(str)
                        )

                        replay_probability_chart = (
                            build_probability_chart(
                                probability_data,
                                threshold
                            )
                        )

                        probability_placeholder.altair_chart(
                            replay_probability_chart,
                            use_container_width=True
                        )

                        display_results = current_results.copy()

                        display_results[
                            "Attack Probability"
                        ] = display_results[
                            "Attack Probability"
                        ].round(4)

                        display_results["Prediction"] = [
                            "⚠️ ATTACK"
                            if value == "ATTACK"
                            else "✅ NORMAL"
                            for value in display_results[
                                "Prediction"
                            ]
                        ]

                        history_placeholder.dataframe(
                            display_results,
                            use_container_width=True,
                            hide_index=True,
                        )

                        if position < total_flows:
                            time.sleep(replay_interval)

                    total_placeholder.success(
                        f"Replay completed: "
                        f"{total_flows} flow(s) processed."
                    )

                    if attack_count > 0:
                        alert_placeholder.warning(
                            f"⚠️ Replay Summary: "
                            f"{attack_count} suspicious flow(s) "
                            f"detected out of {total_flows}."
                        )
                    else:
                        alert_placeholder.success(
                            "✅ Replay Summary: No suspicious "
                            "network flows detected."
                        )

        except Exception as error:
            st.error(f"Failed to run flow replay: {error}")
