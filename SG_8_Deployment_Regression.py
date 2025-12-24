import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle



st.set_page_config(page_title="student performance anlysis", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("StudentPerformance.csv")

df = load_data()

menu = st.sidebar.radio("Menu", ["Home", "EDA", "Visualizations","Modelling","Predictions"])

if menu == "Home":
    st.title("Student Performance Analysis Dashboard")
    st.subheader("An interactive dashboard to analyze student performance data")
    st.write("Data Overview:")
    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Data:", df.shape[0])
    col2.metric("Average Performance Score:", f"{df['Performance Index'].mean():.2f}")
    col3.metric("Highest Performance Score:", f"{df['Performance Index'].max()}")

elif menu == "EDA":
    st.title("Exploratory Data Analysis")

    st.subheader("Data Statistics")
    st.write(df.describe())

    col1, col2 = st.columns(2)
    col1.write(f"Null Values: {df.isnull().sum().sum()}")
    col2.write(f"Duplicate Rows: {df.duplicated().sum()}")

elif menu == "Visualizations":
    st.title("📈 Visualisasi Data")
    
    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    df_num = df.copy()
    df_num['Extracurricular Activities'] = df_num['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_num.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig)
    
    # Scatter Plots
    st.subheader("Hubungan Fitur dengan Performance")
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots()
        ax.scatter(df['Hours Studied'], df['Performance Index'], alpha=0.5)
        ax.set_xlabel('Hours Studied')
        ax.set_ylabel('Performance Index')
        st.pyplot(fig)
    
    with col2:
        fig, ax = plt.subplots()
        ax.scatter(df['Previous Scores'], df['Performance Index'], alpha=0.5, color='green')
        ax.set_xlabel('Previous Scores')
        ax.set_ylabel('Performance Index')
        st.pyplot(fig)

elif menu == "Modelling":
    st.title("Modelling Random Forest")
    df_model = df.copy()
    df_model["Extracurricular Activities"] = df_model["Extracurricular Activities"].map({"yes": 1, "no": 0})
    X = df_model.drop("Performance Index", axis=1)
    y = df_model["Performance Index"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    st.write(f"Data Split: {X_train.shape[0]} training samples and {X_test.shape[0]} testing samples.")

    if st.button("Train Model"):
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X_train, y_train)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        st.write("Model Berhasil Dilatih!")

        col1, col2 = st.columns(2)
        col1.metric("Training R² Score:", f"{train_r2:.2f}")
        col2.metric("Testing R² Score:", f"{test_r2:.2f}")
        st.write(f"Testing RMSE: {test_rmse:.2f}")

        with open("student_performance_model.pkl", "wb") as f:
            pickle.dump(model, f)
        st.success("Model saved as 'student_performance_model.pkl'")

elif menu == "Predictions":
    st.title("Model Predictions")

    try:
        with open("student_performance_model.pkl", "rb") as f:
            model = pickle.load(f)
        st.write("Model loaded successfully!")

        col1, col2 = st.columns(2)
        with col1:
            hours = st.slider("Study Hours", 0, 10, 5)
            prev_scores = st.slider("Previous Scores", 0, 100, 75)
            extra = st.selectbox("Extracurricular Activities", ["yes", "no"])

        with col2:
            sleep = st.slider("Sleep Hours", 0, 12, 7)
            sample = st.slider("Sample Question Practice", 0,10,5)

        if st.button("Predict Performance Index"):
            extra_mapped = 1 if extra == "yes" else 0

            input_df = pd.DataFrame({
                "Hours Studied": [hours],
                "Previous Scores": [prev_scores],
                "Extracurricular Activities": [extra_mapped],
                "Sleep Hours": [sleep],
                "Sample Question Papers Practiced": [sample]
            })

            prediction = model.predict(input_df)[0]

            st.success(f"Predicted Performance Index: {prediction:.2f}")

            if prediction >= 85:
                st.balloons()
                st.write("Excellent performance! Keep up the great work!")
            elif prediction >= 60:
                st.write("Good performance! There's room for improvement.")
            else:
                st.write("Needs improvement. Keep trying!")

    except FileNotFoundError:
        st.error("Model file not found. Please train the model first in the 'Modelling' section.")