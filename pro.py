import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression



@st.cache_data
def load_dataset(path="diabetes.csv"):
    return pd.read_csv(path)



def preprocess_data(df):
    df = df.copy()

    cols_with_zero_as_missing = [
        "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
    ]

    for col in cols_with_zero_as_missing:
        df[col] = df[col].replace(0, df[col].median())

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return X, y



@st.cache_resource
def train_model(X, y):
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    return model, scaler



def main():
    st.set_page_config(
        page_title="Diabetes Prediction System",
        layout="centered"
    )

    st.title("Predictive Healthcare System")
    st.subheader("Diabetes Risk Prediction")

    st.write(
        "Enter patient details below to predict the risk of diabetes "
        "using a machine learning model."
    )

   
    try:
        df = load_dataset("diabetes.csv")
    except FileNotFoundError:
        st.error("diabetes.csv file not found.")
        return

    X, y = preprocess_data(df)
    model, scaler = train_model(X, y)

   
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.slider("Glucose", 50.0, 200.0, 120.0)
        blood_pressure = st.slider("Blood Pressure", 30.0, 130.0, 70.0)
        skin_thickness = st.slider("Skin Thickness", 0.0, 100.0, 20.0)

    with col2:
        insulin = st.slider("Insulin", 0.0, 900.0, 80.0)
        bmi = st.slider("BMI", 10.0, 70.0, 30.0)
        dpf = st.slider("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.slider("Age", 10, 100, 33)

   
    if st.button("Predict Diabetes Risk"):
        input_data = np.array([[pregnancies, glucose, blood_pressure,
                                skin_thickness, insulin, bmi, dpf, age]])

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(f"High Risk of Diabetes\n\nProbability: {probability:.2f}")
        else:
            st.success(f"Low Risk of Diabetes\n\nProbability: {probability:.2f}")

       


if __name__ == "__main__":
    main()
