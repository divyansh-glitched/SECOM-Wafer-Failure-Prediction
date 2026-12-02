
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SECOM | Wafer Quality Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM TRANSFORMER
# =========================================================

class MissingColumnRemover(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.50):
        self.threshold = threshold

    def fit(self, X, y=None):

        missing_percentage = X.isnull().mean()

        self.selected_columns_ = missing_percentage[
            missing_percentage <= self.threshold
        ].index.tolist()

        if len(self.selected_columns_) == 0:
            raise ValueError(
                "No features remain after missing-column removal."
            )

        return self

    def transform(self, X):
        return X.loc[:, self.selected_columns_]


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

MODEL_PATH = (
    Path(__file__).parent
    / "model_artifacts"
    / "secom_model.joblib"
)


@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


try:

    model_bundle = load_model()

    best_model = model_bundle["model"]
    threshold = model_bundle["threshold"]
    feature_columns = model_bundle["feature_columns"]

except Exception as e:

    st.error(f"Unable to load the trained model: {e}")
    st.stop()


# =========================================================
# 4. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E2E8F0;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background-color: transparent;
}

section[data-testid="stSidebar"] {
    background-color: #111C30;
    border-right: 1px solid #26354D;
}

h1, h2, h3 {
    color: #F8FAFC;
}

p, label {
    color: #A9B8CC;
}

.hero {
    background: linear-gradient(120deg, #14243D, #123B59);
    border: 1px solid #285477;
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 34px;
    font-weight: 750;
    color: #F8FAFC;
    margin-bottom: 8px;
}

.hero-subtitle {
    font-size: 15px;
    color: #B7CCE0;
}

.section-heading {
    font-size: 21px;
    font-weight: 650;
    color: #F1F5F9;
    margin-top: 15px;
    margin-bottom: 15px;
}

[data-testid="stMetric"] {
    background-color: #151F32;
    border: 1px solid #26354D;
    padding: 20px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: #A9B8CC;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

.stButton > button {
    background-color: #0284C7;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 20px;
    font-weight: 650;
    width: 100%;
}

.stButton > button:hover {
    background-color: #0369A1;
    color: white;
    border: none;
}

.stDownloadButton > button {
    background-color: #164E63;
    color: white;
    border: 1px solid #0E7490;
    border-radius: 9px;
}

[data-testid="stFileUploader"] {
    background-color: #151F32;
    border: 1px dashed #38BDF8;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #26354D;
    border-radius: 10px;
}

hr {
    border-color: #26354D;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## SECOM ANALYTICS")

    st.caption("SEMICONDUCTOR QUALITY SYSTEM")

    st.divider()

    st.markdown("### Project Overview")

    st.write(
        "An intelligent machine learning system "
        "designed to identify potential semiconductor "
        "wafer failures using sensor measurements."
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** PCA + LinearSVC")

    st.write("**Preprocessing:**")

    st.write("- Missing value imputation")
    st.write("- Missing column removal")
    st.write("- Variance filtering")
    st.write("- Standard scaling")
    st.write("- Principal Component Analysis")

    st.divider()

    st.markdown("### Dataset Information")

    st.write("**Sensor Features:** 590")

    st.write("**Prediction Classes:** 2")

    st.write("**Failure Class:** Fail (1)")

    st.write("**Normal Class:** Pass (0)")

    st.divider()

    st.caption("SECOM Semiconductor Failure Prediction Project")


# =========================================================
# 6. MAIN HEADER
# =========================================================

st.markdown(
    '<div class="hero">'
    '<div class="hero-title">Semiconductor Wafer Quality Prediction</div>'
    '<div class="hero-subtitle">'
    'AI-powered failure detection using sensor data, '
    'dimensionality reduction and machine learning.'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)

# =========================================================
# 7. TOP METRICS
# =========================================================

st.markdown('<div class="section-heading">System Overview</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Sensor Features",
        value=f"{len(feature_columns)}"
    )

with col2:
    st.metric(
        label="Prediction Classes",
        value="02"
    )

with col3:
    st.metric(
        label="ML Algorithm",
        value="PCA + SVM"
    )


st.divider()


# =========================================================
# 8. CSV UPLOAD
# =========================================================

st.markdown(
    '<div class="section-heading">Upload Wafer Sensor Data</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a CSV file containing the required "
    "590 sensor measurement columns."
)

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"],
    help="Upload wafer sensor measurements in CSV format."
)


# =========================================================
# 9. PROCESS UPLOADED FILE
# =========================================================

if uploaded_file is not None:

    try:

        input_data = pd.read_csv(uploaded_file)

        if input_data.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        st.success(
            f"File uploaded successfully! "
            f"{len(input_data)} wafer records detected."
        )

        # Check required features
        missing_features = [
            col for col in feature_columns
            if col not in input_data.columns
        ]

        if missing_features:

            st.error(
                f"The uploaded file is missing "
                f"{len(missing_features)} required sensor features."
            )

            with st.expander("View missing features"):
                st.write(missing_features)

        else:

            # Select features in original training order
            X_input = input_data[feature_columns].copy()

            # Convert sensor values to numeric
            X_input = X_input.apply(
                pd.to_numeric,
                errors="coerce"
            )

            st.info(
                "All required sensor features are available. "
                "Extra columns such as Time and Pass/Fail "
                "will not be used for prediction."
            )

            # Preview uploaded data
            with st.expander("Preview uploaded sensor data"):

                st.dataframe(
                    input_data.head(10),
                    use_container_width=True
                )

            st.divider()

            # =================================================
            # 10. PREDICTION
            # =================================================

            st.markdown(
                '<div class="section-heading">Run Prediction</div>',
                unsafe_allow_html=True
            )

            if st.button(
                "Predict Wafer Quality",
                type="primary"
            ):

                with st.spinner(
                    "Analyzing sensor measurements..."
                ):

                    # Decision scores
                    decision_scores = (
                        best_model.decision_function(X_input)
                    )

                    # Apply validation-selected threshold
                    predictions = (
                        decision_scores >= threshold
                    ).astype(int)

                    # Create results
                    results = input_data.copy()

                    results["Prediction"] = np.where(
                        predictions == 1,
                        "Fail",
                        "Pass"
                    )

                    results["Decision Score"] = decision_scores

                    # Calculate counts
                    total_wafers = len(predictions)

                    failed_wafers = int(
                        np.sum(predictions == 1)
                    )

                    passed_wafers = (
                        total_wafers - failed_wafers
                    )

                    pass_percentage = (
                        passed_wafers / total_wafers
                    ) * 100

                    fail_percentage = (
                        failed_wafers / total_wafers
                    ) * 100

                    # Store results in session state
                    st.session_state["results"] = results
                    st.session_state["total_wafers"] = total_wafers
                    st.session_state["passed_wafers"] = passed_wafers
                    st.session_state["failed_wafers"] = failed_wafers
                    st.session_state["pass_percentage"] = pass_percentage
                    st.session_state["fail_percentage"] = fail_percentage

            # =================================================
            # 11. DISPLAY PREDICTION RESULTS
            # =================================================

            if "results" in st.session_state:

                results = st.session_state["results"]

                total_wafers = st.session_state["total_wafers"]
                passed_wafers = st.session_state["passed_wafers"]
                failed_wafers = st.session_state["failed_wafers"]

                pass_percentage = st.session_state["pass_percentage"]
                fail_percentage = st.session_state["fail_percentage"]

                st.divider()

                st.markdown(
                    '<div class="section-heading">Prediction Summary</div>',
                    unsafe_allow_html=True
                )

                # Summary cards
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Total Wafers",
                        f"{total_wafers:,}"
                    )

                with col2:
                    st.metric(
                        "Predicted Pass",
                        f"{passed_wafers:,}",
                        f"{pass_percentage:.2f}%"
                    )

                with col3:
                    st.metric(
                        "Predicted Fail",
                        f"{failed_wafers:,}",
                        f"{fail_percentage:.2f}%"
                    )

                st.divider()

                # =================================================
                # 12. VISUALIZATION
                # =================================================

                st.markdown(
                    '<div class="section-heading">Prediction Analytics</div>',
                    unsafe_allow_html=True
                )

                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:

                    st.markdown("#### Wafer Distribution")

                    fig, ax = plt.subplots(figsize=(5, 4))

                    fig.patch.set_facecolor("#151F32")
                    ax.set_facecolor("#151F32")

                    values = [
                        passed_wafers,
                        failed_wafers
                    ]

                    labels = ["Pass", "Fail"]

                    wedges, texts, autotexts = ax.pie(
                        values,
                        labels=labels,
                        autopct="%1.1f%%",
                        startangle=90,
                        wedgeprops={
                            "width": 0.38,
                            "edgecolor": "#151F32"
                        },
                        textprops={
                            "color": "white",
                            "fontsize": 11
                        }
                    )

                    for text in autotexts:
                        text.set_color("white")
                        text.set_fontweight("bold")

                    ax.set_title(
                        "Predicted Wafer Quality",
                        color="white",
                        fontsize=13,
                        pad=15
                    )

                    st.pyplot(fig)
                    plt.close(fig)

                with chart_col2:

                    st.markdown("#### Prediction Counts")

                    chart_data = pd.DataFrame({
                        "Prediction": ["Pass", "Fail"],
                        "Number of Wafers": [
                            passed_wafers,
                            failed_wafers
                        ]
                    })

                    st.bar_chart(
                        chart_data,
                        x="Prediction",
                        y="Number of Wafers",
                        color="#38BDF8",
                        use_container_width=True
                    )

                st.divider()

                # =================================================
                # 13. DETAILED RESULTS
                # =================================================

                st.markdown(
                    '<div class="section-heading">Detailed Prediction Results</div>',
                    unsafe_allow_html=True
                )

                display_results = pd.DataFrame({
                    "Wafer ID": range(1, total_wafers + 1),
                    "Prediction": results["Prediction"],
                    "Decision Score": results["Decision Score"]
                })

                st.dataframe(
                    display_results,
                    use_container_width=True,
                    hide_index=True
                )

                # =================================================
                # 14. DOWNLOAD REPORT
                # =================================================

                st.divider()

                st.markdown(
                    '<div class="section-heading">Export Results</div>',
                    unsafe_allow_html=True
                )

                csv_output = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Complete Prediction Report",
                    data=csv_output,
                    file_name="SECOM_Wafer_Predictions.csv",
                    mime="text/csv"
                )

                st.caption(
                    "The exported report includes the original "
                    "uploaded columns, predicted class and decision score."
                )

                # =================================================
                # 15. INTERPRETATION
                # =================================================

                st.divider()

                st.markdown(
                    '<div class="section-heading">Prediction Interpretation</div>',
                    unsafe_allow_html=True
                )

                st.write(
                    f"Out of {total_wafers:,} wafer records, "
                    f"the model classified {passed_wafers:,} as Pass "
                    f"and {failed_wafers:,} as Fail."
                )

                st.warning(
                    "These results are model predictions, not verified "
                    "manufacturing outcomes. Decision scores are not "
                    "failure probabilities. Actual performance should "
                    "be assessed using independently labelled data."
                )

    except Exception as e:

        st.error(
            f"An error occurred while processing the file: {e}"
        )


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown(
    '<div style="text-align:center; color:#64748B; padding:15px;">'
    '<p>SECOM Semiconductor Wafer Failure Prediction</p>'
    '<p style="font-size:12px;">'
    'Machine Learning Project | PCA + LinearSVC'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)