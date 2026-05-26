import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

import matplotlib.pyplot as plt

st.set_page_config(
    page_title="EduPredict",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================
# MODERN UI DESIGN
# =====================================

st.markdown("""
<style>

.main {
    background-color: #0f172a;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827 0%, #1e293b 100%);
}

h1, h2, h3 {
    color: white !important;
    font-weight: 700;
}

p, label, div {
    color: #e2e8f0;
}

.stButton>button {
    width: 100%;
    border-radius: 12px;
    height: 3em;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #334155;
}

.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
}

.block-container {
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
    padding: 40px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 50px;
    margin-bottom: 10px;
}

.hero p {
    font-size: 20px;
    color: #f8fafc;
}

.card {
    background-color: #1e293b;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #334155;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

st.title("EduPredict: Student Performance Prediction System")
st.write("Business Intelligence Final Project")

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "Upload Dataset",
        "Preprocessing",
        "Train Models",
        "Evaluation",
        "Prediction"
    ]
)

# =====================================
# SESSION STORAGE
# =====================================

if 'data' not in st.session_state:
    st.session_state.data = None

if 'X_train' not in st.session_state:
    st.session_state.X_train = None

if 'X_test' not in st.session_state:
    st.session_state.X_test = None

if 'y_train' not in st.session_state:
    st.session_state.y_train = None

if 'y_test' not in st.session_state:
    st.session_state.y_test = None

if 'models' not in st.session_state:
    st.session_state.models = {}

# =====================================
# HOME PAGE
# =====================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>EduPredict AI</h1>
        <p>Student Performance Prediction and Analytics System</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Algorithms", "3")

    with col2:
        st.metric("Prediction Type", "Pass/Fail")

    with col3:
        st.metric("System Type", "Business Intelligence")

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.header("Project Overview")

    st.write("""
    This intelligent predictive analytics system helps schools identify students at risk using machine learning models.

    The application compares three powerful algorithms:

    - K-Nearest Neighbor (KNN)
    - Support Vector Machine (SVM)
    - Artificial Neural Network (ANN)

    Core Features:
    - Upload and analyze datasets
    - Automatic preprocessing
    - Train multiple machine learning models
    - Evaluate model performance
    - Generate predictions instantly
    - Compare algorithms visually
    """)

    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("System Workflow")

    st.info(
        "Dataset Upload → Data Cleaning → Feature Scaling → Model Training → Evaluation → Prediction"
    )

# =====================================
# UPLOAD DATASET
# =====================================

elif page == "Upload Dataset":
    st.header("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state.data = df

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df)

        st.subheader("Dataset Information")
        st.write("Rows:", df.shape[0])
        st.write("Columns:", df.shape[1])

        st.subheader("Missing Values")
        st.write(df.isnull().sum())

# =====================================
# PREPROCESSING
# =====================================

elif page == "Preprocessing":
    st.header("Data Preprocessing")

    if st.session_state.data is None:
        st.warning("Please upload a dataset first.")

    else:
        df = st.session_state.data.copy()

        st.subheader("Current Dataset")
        st.dataframe(df.head())

        target_column = st.selectbox(
            "Select Target Column",
            df.columns
        )

        if st.button("Start Preprocessing"):

            # HANDLE MISSING VALUES
            numeric_cols = df.select_dtypes(include=np.number).columns
            categorical_cols = df.select_dtypes(exclude=np.number).columns

            if len(numeric_cols) > 0:
                num_imputer = SimpleImputer(strategy='mean')
                df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

            if len(categorical_cols) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

            # ENCODE CATEGORICAL DATA
            encoders = {}

            for col in categorical_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                encoders[col] = le

            # SPLIT FEATURES AND TARGET
            X = df.drop(columns=[target_column])
            y = df[target_column]

            # CONVERT CONTINUOUS VALUES TO CLASSES
            if y.dtype != 'object' and y.nunique() > 10:
                y = y.apply(lambda x: 1 if x >= 75 else 0)

            # SCALE FEATURES
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            st.session_state.scaler = scaler

            # TRAIN TEST SPLIT
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled,
                y,
                test_size=0.2,
                random_state=42
            )

            # STORE IN SESSION
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test

            st.success("Preprocessing Completed!")

            st.subheader("Processed Dataset")
            st.dataframe(df.head())

# =====================================
# TRAIN MODELS
# =====================================

elif page == "Train Models":
    st.header("Train Machine Learning Models")

    if st.session_state.X_train is None:
        st.warning("Please preprocess the dataset first.")

    else:
        X_train = st.session_state.X_train
        y_train = st.session_state.y_train

        if st.button("Train All Models"):

            # =====================
            # KNN
            # =====================
            knn = KNeighborsClassifier(n_neighbors=5)
            knn.fit(X_train, y_train)

            st.session_state.models['KNN'] = knn

            # =====================
            # SVM
            # =====================
            svm = SVC(probability=True)
            svm.fit(X_train, y_train)

            st.session_state.models['SVM'] = svm

            # =====================
            # ANN
            # =====================
            ann = Sequential()

            ann.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))
            ann.add(Dense(32, activation='relu'))
            ann.add(Dense(1, activation='sigmoid'))

            ann.compile(
                optimizer='adam',
                loss='binary_crossentropy',
                metrics=['accuracy']
            )

            ann.fit(
                X_train,
                y_train,
                epochs=20,
                batch_size=32,
                verbose=0
            )

            st.session_state.models['ANN'] = ann

            st.success("All models trained successfully!")

# =====================================
# EVALUATION
# =====================================

elif page == "Evaluation":
    st.header("Model Evaluation")

    if len(st.session_state.models) == 0:
        st.warning("Please train the models first.")

    else:
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test

        results = []

        for name, model in st.session_state.models.items():

            # ANN PREDICTIONS
            if name == 'ANN':
                y_pred_prob = model.predict(X_test)
                y_pred = (y_pred_prob > 0.5).astype(int)
                y_pred = y_pred.flatten()

            else:
                y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')

            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1
            })

            st.subheader(f"{name} Results")

            st.write(f"Accuracy: {accuracy:.4f}")
            st.write(f"Precision: {precision:.4f}")
            st.write(f"Recall: {recall:.4f}")
            st.write(f"F1 Score: {f1:.4f}")

            # CONFUSION MATRIX
            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots()
            ax.imshow(cm)
            ax.set_title(f'{name} Confusion Matrix')

            for i in range(len(cm)):
                for j in range(len(cm[0])):
                    ax.text(j, i, cm[i, j], ha='center', va='center')

            st.pyplot(fig)

            st.text(classification_report(y_test, y_pred))

        st.subheader("Model Comparison")

        results_df = pd.DataFrame(results)
        st.dataframe(results_df)

# =====================================
# PREDICTION PAGE
# =====================================
elif page == "Prediction":

    st.header("Student Performance Prediction")

    if len(st.session_state.models) == 0:
        st.warning("Please train models first.")

    else:

        st.subheader("Enter Student Information")

        study_hours = st.number_input(
            "Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=5.0
        )

        previous_exam_score = st.number_input(
            "Previous Exam Score",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        if st.button("Predict"):

            sample = np.array([
                study_hours,
                previous_exam_score
            ]).reshape(1, -1)

            # SCALE INPUT
            sample = st.session_state.scaler.transform(sample)

            st.subheader("Predictions")

            for name, model in st.session_state.models.items():

                if name == 'ANN':

                    pred = model.predict(sample, verbose=0)
                    prediction = int(pred[0][0] > 0.5)

                else:

                    prediction = model.predict(sample)[0]

                if prediction == 1:
                    result = "PASS"
                else:
                    result = "FAIL"

                st.success(f"{name}: {result}")

# =====================================
# FOOTER
# =====================================

st.sidebar.markdown("---")
st.sidebar.write("Developed for Business Intelligence Final Project")

# =====================================
# RUN COMMAND
# =====================================

# Save this file as IS108.py
# Run using:
# streamlit run IS108.py
