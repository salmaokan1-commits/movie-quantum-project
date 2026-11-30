import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==================================================
# LOAD MODEL
# ==================================================

st.set_page_config(
    page_title="Movie Success Prediction",
    page_icon=None,
    layout="wide"
)

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

h1 {
    font-weight: 700;
}

[data-testid="stMetricValue"] {
    font-size: 2rem;
}

.block-container {
    padding-top: 2rem;
}

</style>
""",
unsafe_allow_html=True)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "random_forest_model.pkl"
SCALER_PATH = PROJECT_DIR / "models" / "scaler.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


model = load_model()
scaler = load_scaler()


# ==================================================
# SIDEBAR MENU
# ==================================================

st.sidebar.title(
    "Application Menu"
)

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "Prediction",
        "Model Performance",
        "About Project"
    ]
)

# ==================================================
# HOME
# ==================================================

if menu == "Home":

    st.title("Movie Success Prediction")

    st.caption(
        "Machine Learning Web Application for Movie Classification"
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Movies",
            "4,803"
        )

    with col2:
        st.metric(
            "Models",
            "4"
        )

    with col3:
        st.metric(
            "Final Model",
            "Random Forest"
        )

    st.divider()

    st.subheader(
        "Project Overview"
    )

    st.write(
        """
        This application predicts whether a movie
        is likely to be successful based on
        several movie characteristics.

        Dataset:
        TMDB 5000 Movie Dataset

        Techniques:
        Classification, PCA, Cross Validation,
        and K-Means Clustering.
        """
    )

# ==================================================
# PREDICTION
# ==================================================

elif menu == "Prediction":

    st.title("Movie Success Prediction")
    st.subheader("Movie Information")

    budget = st.number_input(
        "Budget",
        min_value=0.0,
        value=50000000.0
    )

    popularity = st.number_input(
        "Popularity",
        min_value=0.0,
        value=20.0
    )

    revenue = st.number_input(
        "Revenue",
        min_value=0.0,
        value=100000000.0
    )

    runtime = st.number_input(
        "Runtime (minutes)",
        min_value=1.0,
        value=120.0
    )

    vote_count = st.number_input(
        "Vote Count",
        min_value=0.0,
        value=500.0
    )

    if st.button("Predict"):

        data = pd.DataFrame(
            [[
                budget,
                popularity,
                revenue,
                runtime,
                vote_count
            ]],
            columns=[
                "budget",
                "popularity",
                "revenue",
                "runtime",
                "vote_count",
            ],
        )

        data_scaled = scaler.transform(
            data
        )

        prediction = model.predict(
            data_scaled
        )

        if prediction[0] == 1:
            st.success(
                "Movie Predicted as SUCCESS"
            )
        else:
            st.error(
                "Movie Predicted as NOT SUCCESS"
            )

# ==================================================
# MODEL PERFORMANCE
# ==================================================

elif menu == "Model Performance":

    st.title("Model Performance")

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "KNN",
            "SVM",
            "Random Forest"
        ],

        "Accuracy": [
            85.02,
            82.93,
            85.54,
            84.91
        ],

        "Recall": [
            0.33,
            0.41,
            0.32,
            0.43
        ],

        "F1 Score": [
            0.46,
            0.48,
            0.46,
            0.52
        ]
    })

    st.dataframe(results)
    st.bar_chart(
        results.set_index("Model")[["Accuracy"]],
        alt="Model accuracy comparison"
    )

    st.info(
        "Random Forest dipilih sebagai model final karena memiliki Recall dan F1-Score terbaik."
    )

# ==================================================
# ABOUT
# ==================================================

elif menu == "About Project":

    st.subheader("Project Information")
    st.write("""
    Movie Success Classification and Clustering
    Using Machine Learning Techniques
    
    Name:
    Okan Salma Widanar
    
    NIM: A11.2024.16083

    Course:
    Data Mining

    Department:
    Informatics Engineering

    University:
    Universitas Dian Nuswantoro
    """)
