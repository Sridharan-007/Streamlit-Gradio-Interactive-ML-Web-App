import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)

FEATURES = ["pclass", "sex", "age", "fare"]
MODEL_PATH = "model.joblib"


@st.cache_resource
def load_model(path: str):
    """Load the serialized Decision Tree model once and cache it across reruns."""
    return joblib.load(path)


st.title("🚢 Titanic Survival Predictor")
st.write(
    "Explore how passenger class, gender, age, and ticket fare influenced survival "
    "odds using a pruned Decision Tree classifier (`max_depth=4`)."
)

st.divider()

# Input widgets with sensible bounds and defaults
col1, col2 = st.columns(2)

with col1:
    pclass_label = st.selectbox(
        "Passenger Class",
        options=["1st Class (Upper)", "2nd Class (Middle)", "3rd Class (Lower)"],
        index=0,
        help="Ticket class aboard the RMS Titanic.",
    )
    pclass = int(pclass_label[0])

    sex = st.radio(
        "Gender",
        options=["female", "male"],
        horizontal=True,
        help="Encoded as 1 for female and 0 for male to match training.",
    )

with col2:
    age = st.slider(
        "Age (years)",
        min_value=1,
        max_value=80,
        value=28,
        step=1,
    )

    fare = st.slider(
        "Ticket Fare (£)",
        min_value=0.0,
        max_value=515.0,
        value=32.0,
        step=1.0,
        help="Historical fares ranged from £0 to ~£512.",
    )

st.divider()

if st.button("Predict Survival Probability", type="primary", use_container_width=True):
    # Validate model file presence
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file `{MODEL_PATH}` was not found. Please run the training notebook "
            "with `joblib.dump(model, 'model.joblib')` and place it in the app folder."
        )
        st.stop()

    # Validate user inputs
    if not (1 <= age <= 80) or fare < 0:
        st.warning("Please enter valid non-negative values within the supported ranges.")
        st.stop()

    try:
        model = load_model(MODEL_PATH)

        # Build a single-row DataFrame with exact training feature order
        sex_encoded = 1 if sex == "female" else 0
        input_row = pd.DataFrame(
            [[pclass, sex_encoded, float(age), float(fare)]],
            columns=FEATURES,
        )

        survival_prob = float(model.predict_proba(input_row)[0][1])
        prediction = int(model.predict(input_row)[0])

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(
                label="Estimated Survival Probability",
                value=f"{survival_prob:.1%}",
            )
        with res_col2:
            st.metric(
                label="Predicted Outcome",
                value="Survived" if prediction == 1 else "Did Not Survive",
            )

        st.progress(min(max(survival_prob, 0.0), 1.0))

        with st.expander("View Model Input Summary"):
            st.dataframe(input_row, use_container_width=True, hide_index=True)

    except Exception as exc:
        st.error(f"Unable to generate prediction due to an unexpected model error: {exc}")

st.caption(
    "Educational Demo: This prediction comes from a DecisionTreeClassifier(max_depth=4) "
    "trained on the historical Titanic passenger dataset (`pclass`, `sex`, `age`, `fare`). "
    "It illustrates supervised ML deployment and is not real-world advice."
)
