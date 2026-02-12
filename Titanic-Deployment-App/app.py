import os
import streamlit as st
import pandas as pd
import joblib

# Load trained model (path relative to this file)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_titanic_model.pkl")
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Predictor")
st.markdown("Predict whether a passenger would survive the Titanic disaster.")

# Sidebar Inputs
st.sidebar.header("Passenger Details")

pclass = st.sidebar.selectbox("Passenger Class", [1, 2, 3])
sex = st.sidebar.selectbox("Sex", ["male", "female"])
age = st.sidebar.slider("Age", 0, 80, 30)
sibsp = st.sidebar.number_input("Siblings/Spouses Aboard", 0, 8, 0)
parch = st.sidebar.number_input("Parents/Children Aboard", 0, 6, 0)
fare = st.sidebar.number_input("Fare", 0.0, 600.0, 50.0)
embarked = st.sidebar.selectbox("Embarked", ["C", "Q", "S"]) 

# Prepare input
input_data = pd.DataFrame({
    "Pclass": [pclass],
    "Age": [age],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Fare": [fare],
    "FamilySize": [sibsp + parch + 1],
    "Sex_male": [1 if sex == "male" else 0],
    "Embarked_Q": [1 if embarked == "Q" else 0],
    "Embarked_S": [1 if embarked == "S" else 0]
})

# Align with trained model features
for col in model.feature_names_in_:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[model.feature_names_in_]

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    st.subheader("Prediction Result")
    
    if prediction == 1:
        st.success(f"Survival Likely ✅ (Probability: {probability:.2f})")
    else:
        st.error(f"Survival Unlikely ❌ (Probability: {probability:.2f})")
