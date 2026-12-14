
import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="EEG Emotion Recognition",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

/* Main Background */

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Metric Cards */

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

/* Sidebar Background */

[data-testid="stSidebar"] {
    background-color: #172b4d;
}

/* Sidebar Text */

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Navigation Dropdown Background */

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #d1d5db !important;
}

/* Navigation Dropdown Text */

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #172b4d !important;
    -webkit-text-fill-color: #172b4d !important;
}

/* Dropdown Arrow */

[data-testid="stSidebar"] [data-baseweb="select"] svg {
    fill: #172b4d !important;
    color: #172b4d !important;
}

/* Dropdown Options */

[data-baseweb="popover"] {
    background-color: #ffffff !important;
}

[data-baseweb="popover"] li,
[data-baseweb="popover"] [role="option"] {
    color: #172b4d !important;
    background-color: #ffffff !important;
}

/* Sidebar Information Box */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #eaf0f8 !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #172b4d !important;
}

/* Headings */

h1, h2, h3 {
    color: #172b4d;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# PROJECT PATHS
# --------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(
    PROJECT_ROOT, "results", "models"
)

DATA_PATH = os.path.join(
    PROJECT_ROOT, "results", "eeg_features.csv"
)


# --------------------------------
# LOAD MODELS
# --------------------------------

@st.cache_resource
def load_models():

    models = {}

    for target in ["valence", "arousal", "dominance"]:

        path = os.path.join(
            MODEL_DIR,
            f"best_{target}_model.joblib"
        )

        models[target] = joblib.load(path)

    return models


# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_dataset():

    return pd.read_csv(DATA_PATH)


# --------------------------------
# LOAD PROJECT DATA
# --------------------------------

try:

    models = load_models()
    df = load_dataset()

except Exception as e:

    st.error(f"Unable to load project data: {e}")
    st.stop()


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("🧠 EEG Dashboard")

st.sidebar.write("Emotion Recognition System")

st.sidebar.divider()

page = st.sidebar.selectbox(
    "Navigation",
    [
        "Dashboard",
        "Prediction",
        "Dataset Information"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Minor Project\n\n"
    "Emotion Recognition Using EEG\n\n"
    "Dataset: DREAMER"
)


# --------------------------------
# HEADER
# --------------------------------

st.title("🧠 EEG Emotion Recognition System")

st.write(
    "A Machine Learning Based System "
    "for Emotion Score Prediction Using EEG Signals."
)

st.divider()


# --------------------------------
# DASHBOARD PAGE
# --------------------------------

if page == "Dashboard":

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Total EEG Segments",
            f"{len(df):,}"
        )

    with col2:

        st.metric(
            "Extracted Features",
            "168"
        )

    with col3:

        st.metric(
            "Total Subjects",
            "23"
        )

    st.divider()

    st.subheader("About the System")

    st.write(
        "This project uses EEG signals from the "
        "DREAMER dataset to predict three emotional "
        "dimensions: Valence, Arousal and Dominance."
    )

    st.write(
        "**Valence:** Represents the positive or "
        "negative nature of an emotional experience."
    )

    st.write(
        "**Arousal:** Represents the level of "
        "emotional activation."
    )

    st.write(
        "**Dominance:** Represents the feeling "
        "of control over an emotional experience."
    )

    st.divider()

    st.subheader("Machine Learning Models")

    model_data = pd.DataFrame({

        "Target": [
            "Valence",
            "Arousal",
            "Dominance"
        ],

        "Selected Model": [
            "Logistic Regression",
            "Logistic Regression",
            "SVM"
        ]

    })

    st.dataframe(
        model_data,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------
# PREDICTION PAGE
# --------------------------------

elif page == "Prediction":

    st.subheader("Emotion Score Prediction")

    st.write(
        "Select an EEG segment and click the button "
        "to predict its emotional scores."
    )

    segment_index = st.number_input(
        "Select EEG Segment Number",
        min_value=1,
        max_value=len(df),
        value=1,
        step=1
    )

    st.caption(
        f"Available EEG segments: {len(df):,}"
    )

    if st.button(
        "Predict Emotion",
        type="primary",
        use_container_width=True
    ):

        try:

            predictions = {}

            for target, model_data in models.items():

                model = model_data["model"]

                feature_columns = model_data[
                    "feature_columns"
                ]

                input_data = df[
                    feature_columns
                ].iloc[[segment_index - 1]]

                predictions[target] = int(
                    model.predict(input_data)[0]
                )

            st.divider()

            st.subheader("🎯 Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Valence",
                    f"{predictions['valence']} / 5"
                )

            with col2:

                st.metric(
                    "Arousal",
                    f"{predictions['arousal']} / 5"
                )

            with col3:

                st.metric(
                    "Dominance",
                    f"{predictions['dominance']} / 5"
                )

            st.success(
                "Prediction completed successfully!"
            )

            st.divider()

            # --------------------------------
            # SCORE VISUALIZATION
            # --------------------------------

            st.subheader("📊 Score Visualization")

            chart_data = pd.DataFrame({
                "Emotion": [
                    "Valence",
                    "Arousal",
                    "Dominance"
                ],

                "Predicted Score": [
                    predictions["valence"],
                    predictions["arousal"],
                    predictions["dominance"]
                ]
            })

            st.bar_chart(
                chart_data.set_index("Emotion"),
                y="Predicted Score",
                y_label="Score (1-5)",
                x_label="Emotion"
            )

            st.caption(
                "Scores range from 1 to 5. "
                "These are predicted scores, not "
                "direct emotion labels."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# --------------------------------
# DATASET INFORMATION PAGE
# --------------------------------

elif page == "Dataset Information":

    st.subheader("📊 DREAMER Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Records",
            f"{len(df):,}"
        )

    with col2:

        st.metric(
            "Total Columns",
            f"{len(df.columns)}"
        )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.divider()

    st.subheader("Feature Information")

    feature_columns = models["valence"]["feature_columns"]

    st.write(
        f"Total extracted EEG features: {len(feature_columns)}"
    )

    with st.expander("View EEG Feature Names"):

        st.write(feature_columns)


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Minor Project | Emotion Recognition Using EEG | "
    "DREAMER Dataset"
)
