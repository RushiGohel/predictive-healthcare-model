import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)




def load_dataset(path="diabetes.csv"):
    data = pd.read_csv(path)
    return data



def preprocess_data(df):
    df = df.copy()

    cols_with_zero_as_missing = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    for col in cols_with_zero_as_missing:
        zero_count = (df[col] == 0).sum()
        if zero_count > 0:
            median_value = df[col].median()
            df.loc[df[col] == 0, col] = median_value

    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return X, y



@st.cache_resource
def train_model_and_scaler(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    return model, scaler, acc, cm, report



def main():
    st.set_page_config(
        page_title="Diabetes Risk Prediction",
        page_icon="",
        layout="centered",
    )

    st.title("Predictive Healthcare Model")
    st.subheader("Diabetes Risk Prediction using Machine Learning")

    st.write(
        """
        This app uses the **Pima Indians Diabetes Dataset** and a 
        **Logistic Regression** model to predict whether a person 
        is at risk of diabetes based on health parameters.
        """
    )

   
    try:
        df = load_dataset("diabetes.csv")
    except FileNotFoundError:
        st.error(
            "'diabetes.csv' not found.\n\n"
            "Please place the dataset in the same folder as this app and name it **diabetes.csv**."
        )
        return

    
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Model Overview", "Predict Risk"])

   
    X, y = preprocess_data(df)
    model, scaler, acc, cm, report = train_model_and_scaler(X, y)

    if page == "Model Overview":
        show_model_overview(df, acc, cm, report)
    else:
        show_prediction_page(df, model, scaler)



def show_model_overview(df, acc, cm, report):
    st.header(" Dataset & Model Performance")

    with st.expander(" View raw dataset"):
        st.dataframe(df.head())

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model Accuracy", f"{acc*100:.2f}%")
    with col2:
        st.write("Samples:", len(df))

    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        xlabel="Predicted",
        ylabel="Actual",
        title="Confusion Matrix",
    )

   
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    st.pyplot(fig)

    st.subheader("Class-wise Metrics")
    st.write("**0 = No Diabetes, 1 = Diabetes**")

    metrics_df = pd.DataFrame(report).transpose()
    st.dataframe(metrics_df.round(3))


def show_prediction_page(df, model, scaler):
    st.header(" Predict Diabetes Risk")

    st.write("Enter patient information below to get risk prediction:")

    # Get min/max/median for sensible slider ranges
    def col_stats(name, default="median"):
        col = df[name]
        if default == "median":
            return float(col.min()), float(col.max()), float(col.median())
        else:
            return float(col.min()), float(col.max()), float(col.mean())

    c1, c2 = st.columns(2)

    with c1:
        preg_min, preg_max, preg_def = col_stats("Pregnancies")
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=int(preg_min),
            max_value=int(preg_max),
            value=int(preg_def),
            step=1,
        )

        glu_min, glu_max, glu_def = col_stats("Glucose")
        glucose = st.slider(
            "Glucose",
            min_value=float(glu_min),
            max_value=float(glu_max),
            value=float(glu_def),
        )

        bp_min, bp_max, bp_def = col_stats("BloodPressure")
        blood_pressure = st.slider(
            "BloodPressure",
            min_value=float(bp_min),
            max_value=float(bp_max),
            value=float(bp_def),
        )

        st_min, st_max, st_def = col_stats("SkinThickness")
        skin_thickness = st.slider(
            "SkinThickness",
            min_value=float(st_min),
            max_value=float(st_max),
            value=float(st_def),
        )

    with c2:
        ins_min, ins_max, ins_def = col_stats("Insulin")
        insulin = st.slider(
            "Insulin",
            min_value=float(ins_min),
            max_value=float(ins_max),
            value=float(ins_def),
        )

        bmi_min, bmi_max, bmi_def = col_stats("BMI")
        bmi = st.slider(
            "BMI",
            min_value=float(bmi_min),
            max_value=float(bmi_max),
            value=float(bmi_def),
        )

        dpf_min, dpf_max, dpf_def = col_stats("DiabetesPedigreeFunction")
        dpf = st.slider(
            "DiabetesPedigreeFunction",
            min_value=float(dpf_min),
            max_value=float(dpf_max),
            value=float(dpf_def),
        )

        age_min, age_max, age_def = col_stats("Age")
        age = st.slider(
            "Age",
            min_value=float(age_min),
            max_value=float(age_max),
            value=float(age_def),
        )

    if st.button("Predict Diabetes Risk"):
     
        input_data = np.array(
            [[pregnancies, glucose, blood_pressure, skin_thickness,
              insulin, bmi, dpf, age]]
        )

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        st.subheader("Result")
        if prediction == 1:
            st.error(f"High risk of diabetes (probability: {probability:.2f})")
        else:
            st.success(f"Low risk of diabetes (probability: {probability:.2f})")

        st.info(
            " This is a machine-learning-based estimation and **not** a medical diagnosis. "
            "Consult a doctor for professional advice."
        )


if __name__ == "__main__":
    main()
