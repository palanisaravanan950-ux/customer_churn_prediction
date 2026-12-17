# ==========================================
# ENTERPRISE CUSTOMER CHURN STREAMLIT APP
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

st.set_page_config(page_title="Enterprise Churn System", layout="wide")

st.title("🏢 Enterprise Customer Churn Prediction System")

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader("Upload Churn Dataset (CSV)", type=["csv"])

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Data Inspection")
    st.write("Shape:", df.shape)
    st.write(df.head())

    st.write("Missing Values:")
    st.write(df.isnull().sum())

    # Drop ID if exists
    if "CustomerID" in df.columns:
        df = df.drop("CustomerID", axis=1)

    # Convert target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Feature Engineering
    if "TotalCharges" in df.columns and "Tenure" in df.columns:
        df["AvgMonthlySpend"] = df["TotalCharges"] / (df["Tenure"] + 1)

    # ==========================================
    # EDA SECTION
    # ==========================================

    st.subheader("📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots()
        sns.countplot(x="Churn", data=df, ax=ax1)
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots()
        sns.histplot(df["Tenure"], kde=True, ax=ax2)
        st.pyplot(fig2)

    # ==========================================
    # PREPROCESSING
    # ==========================================

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        eval_metric="logloss"
    )

    pipeline = ImbPipeline([
        ("preprocessing", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", model)
    ])

    # ==========================================
    # TRAIN MODEL BUTTON
    # ==========================================

    if st.button("🚀 Train Model"):

        with st.spinner("Training Model..."):
            pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:,1]

        st.success("Model Training Completed!")

        st.subheader("📊 Model Evaluation")

        st.text("Classification Report")
        st.text(classification_report(y_test, y_pred))

        st.write("ROC AUC Score:", roc_auc_score(y_test, y_prob))

        st.write("Confusion Matrix")
        st.write(confusion_matrix(y_test, y_pred))

        # Feature Importance
        st.subheader("🔥 Feature Importance")

        feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
        importances = pipeline.named_steps["classifier"].feature_importances_

        feat_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).head(15)

        st.bar_chart(feat_df.set_index("Feature"))

        # Save model
        import joblib
        joblib.dump(pipeline, "enterprise_churn_model.pkl")
        st.success("Model Saved as enterprise_churn_model.pkl")

    # ==========================================
    # BULK PREDICTION
    # ==========================================

    st.subheader("📂 Bulk Prediction")

    if st.button("Predict on Full Dataset"):

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X)
        probabilities = pipeline.predict_proba(X)[:,1]

        df["Predicted_Churn"] = predictions
        df["Churn_Probability"] = probabilities

        st.write(df.head())

        csv = df.to_csv(index=False).encode()
        st.download_button("Download Predictions", csv, "churn_predictions.csv")

else:
    st.info("Please upload a dataset to begin.")
