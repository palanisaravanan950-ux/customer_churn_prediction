# Customer Churn Prediction and Machine Learning Projects

This repository contains a Streamlit application for exploring customer churn data and training a churn prediction model, along with machine learning practice scripts, datasets, and Jupyter notebooks.

## Main application

`app.py` is the main Streamlit application. It prepares numeric and categorical features, imputes missing values, scales numeric columns, one-hot encodes categorical columns, balances training data with SMOTE, and trains a Random Forest classifier. The app also uses pandas, NumPy, Matplotlib, Seaborn, Plotly, SHAP, and joblib.

The repository also includes `main.py` and `customer.py`, plus notebooks covering algorithms, model tuning, and data analysis. CSV files are sample datasets used for practice and modeling.

## Requirements

Use Python 3.10 or later. Install the application dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install streamlit pandas numpy matplotlib seaborn joblib shap plotly scikit-learn imbalanced-learn
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Run the app

From the repository folder:

```bash
streamlit run app.py
```

If the app asks for a CSV file, provide a dataset with a `Churn` target column. The app may create `churn_model.pkl` when training; this generated model does not need to be committed.

## Repository notes

- Keep source code, notebooks, and small sample datasets that are appropriate to share.
- Check datasets for private or sensitive information before publishing.
- Model files (`*.pkl`) in this project can be very large. GitHub rejects individual files over 100 MB, and these trained artifacts are generally better regenerated locally or stored using Git LFS / external artifact storage.
- Do not commit virtual environments, caches, secrets, or generated model files by default.

## Push to GitHub using Git in Command Prompt

First create an **empty** repository on GitHub and copy its HTTPS URL. Then open Command Prompt and run these commands from the project folder. Replace the URL with your repository URL.

```bat
cd /d "C:\xampp\project\yuvaraja certificate\intern"
git status
git add README.md .gitignore app.py main.py customer.py sync_server.py *.ipynb assets
 git add "Customer Call List.csv" "customer_purchase_ml_dataset.csv" "federated_privacy_ml_dataset_text_numeric_120k.csv" "Iris.csv" "student-mat.csv" "synthetic_customer_churn_100k.csv" "uncleaned_customer_sales.csv" "uncleaned_dataset_practice.csv" "uncleaned_employee_hr.csv"
git status
git commit -m "Add project README and source files"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

If `origin` already exists, update it with `git remote set-url origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git` instead of adding it. Review `git status` before committing to ensure no private data or large model files are staged.
