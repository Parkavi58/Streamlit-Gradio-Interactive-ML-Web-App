import streamlit as st
import pandas as pd
import joblib

FEATURES = ["Pclass", "Sex", "Age", "Fare"]

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# Application title
st.title("Titanic Survival Prediction")

st.write(
    "Enter passenger details to predict "
    "the estimated survival probability."
)

# User inputs
pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["Female", "Male"]
)

age = st.slider(
    "Age",
    1,
    80,
    30
)

fare = st.slider(
    "Ticket Fare",
    0,
    500,
    30
)

# Prediction
if st.button("Predict"):

    try:
        model = load_model()

        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(
            input_data
        )[0][1]

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.0%}"
        )

        if prediction == 1:
            st.success("Prediction: Survived")
        else:
            st.warning("Prediction: Did not survive")

    except FileNotFoundError:
        st.error(
            "Model file is missing. "
            "Please add model.joblib."
        )

    except Exception:
        st.error(
            "Unable to process the input. "
            "Please check the application files."
        )

st.caption(
    "Educational example based on the historical "
    "Titanic dataset. Predictions are not advice."
)