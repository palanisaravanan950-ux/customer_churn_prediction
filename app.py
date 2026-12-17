import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix 
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# -----------------------------
# SHARED FEATURE PREPROCESSING
# -----------------------------

def prepare_features(frame):
    X = frame.drop(columns=["Churn"], errors="ignore").copy()

    for col in X.columns:
        if X[col].dtype.kind in "ifu":
            X[col] = pd.to_numeric(X[col], errors="coerce")
        elif str(X[col].dtype) in ("object", "string", "category"):
            X[col] = X[col].astype("string").fillna("Unknown").astype("object")

    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    return X, numeric, categorical


def build_churn_pipeline(numeric, categorical):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical)
        ],
        remainder="drop"
    )

    return ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", RandomForestClassifier(random_state=42))
    ])


def train_churn_model(frame):
    X, numeric, categorical = prepare_features(frame)
    y = pd.to_numeric(frame["Churn"], errors="coerce")

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_churn_pipeline(numeric, categorical)
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, "churn_model.pkl")
    return pipeline, X, y, X_test, y_test


# -----------------------------
# FULL SCREEN TRANSPARENT BG
# -----------------------------
import base64

def add_bg_overlay(image_path):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    page_bg = f"""
    <style>

    /* Full app background */
    .stApp {{
        background: url("data:image/png;base64,{encoded}") no-repeat center center fixed;
        background-size: cover;
    }}

    /* Dark transparent overlay for readability */
    .stApp::before {{
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(0, 0, 0, 0.55);  /* 👈 control transparency here */
        z-index: 0;
    }}

    /* Make content appear above overlay */
    .block-container {{
        position: relative;
        z-index: 1;
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background: rgba(0, 0, 0, 0.75) !important;
        backdrop-filter: blur(8px);
    }}

    /* Make text white */
    h1, h2, h3, h4, h5, h6, p, label {{
        color: white !important;
    }}

    /* Dataframe & plots background */
    .stDataFrame, .stPlotlyChart, .stPyplot {{
        background: rgba(255,255,255,0.95);
        border-radius: 10px;
        padding: 10px;
    }}

    </style>
    """

    st.markdown(page_bg, unsafe_allow_html=True)




st.set_page_config(page_title="Enterprise Churn AI", layout="wide")

import os
bg_path = os.path.join(os.getcwd(), "assets", "bg.png")
add_bg_overlay(bg_path)

st.title("🚀 Enterprise Customer Churn Intelligence Platform")


menu = st.sidebar.selectbox("Navigation", [
    "📊 Data Inspection",
    "📈 Advanced EDA",
    "📊 Plotly Visualization",   # 👈 ADD THIS
    "⚙ Feature Engineering",
    "🤖 Model Training",
    "📉 Model Evaluation",
    "🔍 Explainability (SHAP)",
    "🔮 Prediction (Single)",
    "📂 Batch Prediction"
])

uploaded_file = st.sidebar.file_uploader("Upload Dataset", type=["csv"])

if uploaded_file is None:
    st.info("Upload dataset to start")
    st.stop()

# -----------------------------
# LOAD & CLEAN DATA
# -----------------------------
df = pd.read_csv(uploaded_file)

# Fix column names
df.columns = df.columns.astype(str)

# Convert numeric safely
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        pass

df = df.infer_objects()


# Convert numeric columns safely
for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
       pass


if "CustomerID" in df.columns:
    df.drop("CustomerID", axis=1, inplace=True)

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Feature Engineering
df["AvgMonthlySpend"] = df["TotalCharges"] / (df["Tenure"] + 1)

df["TenureGroup"] = pd.cut(
    df["Tenure"],
    bins=[0, 12, 24, 48, 72],
    labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]
).astype("object")

# -----------------------------
# DATA INSPECTION
# -----------------------------
if menu == "📊 Data Inspection":

    st.subheader("📂  Dataset View")

    # Arrow-safe copy (do NOT convert everything to string)
    safe_df = df.copy()
    safe_df.columns = safe_df.columns.astype(str)

    # Convert only nullable integer types to normal int
    for col in safe_df.columns:
        if str(safe_df[col].dtype) == "Int64":
            safe_df[col] = safe_df[col].astype("int64")

    st.dataframe(
    safe_df,
    width="stretch",
    height=500
    )

    st.markdown("---")

    st.write("📐 Shape:", df.shape)

    st.write("📊 Missing Values:")
    st.dataframe(df.isnull().sum().reset_index().rename(
        columns={"index": "Column", 0: "Missing_Count"}
    ))

    st.write("🧬 Data Types:")
    st.dataframe(pd.DataFrame({
        "Column": df.columns,
        "DType": df.dtypes.astype(str)
    }))



# -----------------------------
# ADVANCED EDA
# -----------------------------
elif menu == "📈 Advanced EDA":

    st.subheader("Advanced Exploratory Data Analysis")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # ----------------------------
    # 1️⃣ Churn Distribution
    # ----------------------------
    fig1, ax1 = plt.subplots(figsize=(4,3))
    sns.countplot(x="Churn", data=df, ax=ax1)
    ax1.set_title("Churn Distribution")
    st.pyplot(fig1)

    # ----------------------------
    # 2️⃣ Monthly Charges vs Churn
    # ----------------------------
    if "MonthlyCharges" in df.columns:
        fig2, ax2 = plt.subplots(figsize=(4,3))
        sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=ax2)
        ax2.set_title("Monthly Charges vs Churn")
        st.pyplot(fig2)

    # ----------------------------
    # 3️⃣ Tenure vs Churn
    # ----------------------------
    if "Tenure" in df.columns:
        fig3, ax3 = plt.subplots(figsize=(4,3))
        sns.boxplot(x="Churn", y="Tenure", data=df, ax=ax3)
        ax3.set_title("Tenure vs Churn")
        st.pyplot(fig3)

    # ----------------------------
    # 4️⃣ Correlation Heatmap
    # ----------------------------
    fig4, ax4 = plt.subplots(figsize=(5,4))
    sns.heatmap(df[numeric_cols].corr(), 
                annot=True, 
                cmap="coolwarm", 
                ax=ax4)
    ax4.set_title("Correlation Matrix")
    st.pyplot(fig4)

    # ----------------------------
    # 5️⃣ Avg Monthly Spend Distribution
    # ----------------------------
    if "AvgMonthlySpend" in df.columns:
        fig5, ax5 = plt.subplots(figsize=(4,3))
        sns.histplot(df["AvgMonthlySpend"], bins=20, ax=ax5)
        ax5.set_title("Avg Monthly Spend Distribution")
        st.pyplot(fig5)

# -----------------------------
# PLOTLY VISUALIZATION
# -----------------------------
elif menu == "📊 Plotly Visualization":

    st.subheader("Interactive Plotly Visualizations")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    # 1️⃣ Churn Distribution
    fig1 = px.histogram(df, x="Churn", title="Churn Distribution", color="Churn")
    st.plotly_chart(fig1, use_container_width=True)

    # 2️⃣ Monthly Charges vs Churn
    if "MonthlyCharges" in df.columns:
        fig2 = px.box(df, x="Churn", y="MonthlyCharges",
                      title="Monthly Charges vs Churn",
                      color="Churn")
        st.plotly_chart(fig2, use_container_width=True)

    # 3️⃣ Tenure vs Churn
    if "Tenure" in df.columns:
        fig3 = px.box(df, x="Churn", y="Tenure",
                      title="Tenure vs Churn",
                      color="Churn")
        st.plotly_chart(fig3, use_container_width=True)

    # 4️⃣ Correlation Heatmap
    corr = df[numeric_cols].corr()
    fig4 = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns
    ))
    fig4.update_layout(title="Correlation Heatmap")
    st.plotly_chart(fig4, use_container_width=True)

    # 5️⃣ Avg Monthly Spend Distribution
    if "AvgMonthlySpend" in df.columns:
        fig5 = px.histogram(df, x="AvgMonthlySpend",
                            title="Avg Monthly Spend Distribution")
        st.plotly_chart(fig5, use_container_width=True)



# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
elif menu == "⚙ Feature Engineering":

    st.write("Engineered Features:")
    st.dataframe(df[["Tenure", "TotalCharges", "AvgMonthlySpend", "TenureGroup"]].astype(str))

    st.write("Categorical Columns:")
    st.write(df.select_dtypes(include=["object"]).columns.tolist())

    st.write("Numerical Columns:")
    st.write(df.select_dtypes(include=["int64", "float64"]).columns.tolist())

# -----------------------------
# MODEL TRAINING
# -----------------------------
elif menu == "🤖 Model Training":

    st.subheader("Multi-Model Training")

    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from sklearn.metrics import accuracy_score

    X, numeric, categorical = prepare_features(df)
    y = pd.to_numeric(df["Churn"], errors="coerce")
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid].astype(int)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical)
        ],
        remainder="drop"
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss"),
        "Linear Regression (Thresholded)": LinearRegression()
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    for name, model in models.items():
        pipeline = ImbPipeline(steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("classifier", model)
        ])

        with st.spinner(f"Training {name}..."):
            pipeline.fit(X_train, y_train)

        if name == "Linear Regression (Thresholded)":
            preds = (pipeline.predict(X_test) > 0.5).astype(int)
        else:
            preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds)
        results[name] = acc
        joblib.dump(pipeline, f"{name.replace(' ', '_')}.pkl")

    st.success("✅ All models trained successfully!")

    results_df = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy"])
    results_df = results_df.sort_values(by="Accuracy", ascending=False)
    st.dataframe(results_df)

    best_model_name = results_df.iloc[0]["Model"]
    st.success(f"🏆 Best Model: {best_model_name}")

    pipeline = build_churn_pipeline(numeric, categorical)
    with st.spinner("Training default Random Forest model..."):
        pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, "churn_model.pkl")
    st.success("✅ Model trained & saved successfully!")
    st.metric("Validation Accuracy", f"{pipeline.score(X_test, y_test) * 100:.2f}%")

# -----------------------------
# MODEL EVALUATION
# -----------------------------
elif menu == "📉 Model Evaluation":

    try:
        model = joblib.load("churn_model.pkl")
    except Exception:
        model = None

    if model is not None:
        try:
            X, _, _ = prepare_features(df)
            y = pd.to_numeric(df["Churn"], errors="coerce")
            _, X_test, _, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            y_pred = model.predict(X_test)
        except (TypeError, ValueError):
            model = None

    if model is None:
        model, X, y, X_test, y_test = train_churn_model(df)
        y_pred = model.predict(X_test)

    st.text(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", ax=ax)
    st.pyplot(fig)

# -----------------------------
# SHAP EXPLAINABILITY
# -----------------------------
elif menu == "🔍 Explainability (SHAP)":

    try:
        model = joblib.load("churn_model.pkl")
    except:
        st.error("Train model first")
        st.stop()

    X = df.drop("Churn", axis=1)

    rf_model = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]

    X_transformed = preprocessor.transform(X)

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_transformed)

    shap.summary_plot(shap_values[1], X_transformed, show=False)
    st.pyplot(bbox_inches="tight")

# -----------------------------
# SINGLE PREDICTION
# -----------------------------
elif menu == "🔮 Prediction (Single)":

    try:
        model = joblib.load("churn_model.pkl")
    except:
        st.error("Train model first")
        st.stop()

    input_data = {}

    for col in df.drop("Churn", axis=1).columns:
        if df[col].dtype == "object":
            input_data[col] = st.selectbox(col, df[col].dropna().unique())
        else:
            input_data[col] = st.number_input(
                col,
                float(df[col].min()),
                float(df[col].max())
            )

    new_df = pd.DataFrame([input_data])

    if st.button("Predict"):
        pred = model.predict(new_df)[0]
        prob = model.predict_proba(new_df)[0][1]
        st.metric("Churn Probability", f"{prob*100:.2f}%")

# -----------------------------
# BATCH PREDICTION
# -----------------------------
elif menu == "📂 Batch Prediction":

    try:
        model = joblib.load("churn_model.pkl")
    except:
        st.error("Train model first")
        st.stop()

    batch_file = st.file_uploader("Upload Batch CSV", type=["csv"])

    if batch_file:
        batch_df = pd.read_csv(batch_file)
        batch_df["Prediction"] = model.predict(batch_df)
        batch_df["Probability"] = model.predict_proba(batch_df)[:,1]

        st.dataframe(batch_df.head())

        csv = batch_df.to_csv(index=False).encode()
        st.download_button("Download Predictions", csv, "predictions.csv")

