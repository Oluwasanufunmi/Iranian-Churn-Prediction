import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

import warnings
warnings.filterwarnings("ignore")

# PAGE SETTINGS

st.set_page_config(
    page_title="Iranian Customer Churn Prediction",
    layout="wide"
)

# CUSTOM CSS

st.markdown("""<style>
.stApp { background-color: teal; color: black;}

section[data-testid="stSidebar"] { background-color:Bluish;}

h1, h2, h3 { color: black;}

div.stButton > button { width: 100%; background-color: black; color: white; border-radius: 10px;
    padding: 10px; font-size: 16px; }

div.stButton > button:hover { background-color: darkslategray; color: white;}
</style>""", unsafe_allow_html=True)

# TITLE

st.title("Iranian Telecom Customer Churn Prediction")

st.write("""
This app analyzes the Iranian Telecom Customer Churn dataset using multiple 
machine learning models.""")

# LOAD DATA

df = pd.read_csv("Customer Churn.csv")
df.columns = df.columns.str.strip()

df["Churn"] = pd.to_numeric(df["Churn"], errors="coerce")
df = df.dropna(subset=["Churn"])
df["Churn"] = df["Churn"].astype(int)

# FEATURES AND TARGET

X = df.drop("Churn", axis=1)
y = df["Churn"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns


# PREPROCESSING PIPELINE

numeric_transformer = Pipeline([
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# MODELS

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(random_state=42),

    "Gradient Boosting": GradientBoostingClassifier(random_state=42),

    "Support Vector Machine": SVC(probability=True, random_state=42),

    "K-Nearest Neighbors": KNeighborsClassifier(),

    "XGBoost": XGBClassifier( eval_metric="logloss", random_state=42)
}


# HYPERPARAMETER GRIDS

param_grids = {
    "Random Forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5]
    },

    "Gradient Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.01, 0.1],
        "model__max_depth": [3, 5]
    },

    "Support Vector Machine": {
        "model__C": [0.1, 1, 10],
        "model__kernel": ["linear", "rbf"]
    },

    "K-Nearest Neighbors": {
        "model__n_neighbors": [3, 5, 7, 9]
    },

    "XGBoost": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.01, 0.1],
        "model__max_depth": [3, 5]
    }
}


# TRAINING FUNCTION

@st.cache_resource
def train_models():
    results = {}
    best_models = {}
    best_params = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        if name in param_grids:
            grid = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grids[name],
                cv=5,
                scoring="roc_auc",
                n_jobs=-1
            )

            grid.fit(X_train, y_train)

            best_model = grid.best_estimator_
            best_params[name] = grid.best_params_

        else:
            pipeline.fit(X_train, y_train)

            best_model = pipeline
            best_params[name] = "Default Parameters"

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        }

        best_models[name] = best_model

    results_df = pd.DataFrame(results).T.sort_values(
        by="ROC-AUC",
        ascending=False
    )

    best_model_name = results_df.index[0]
    best_model = best_models[best_model_name]

    return results_df, best_models, best_params, best_model_name, best_model


results_df, best_models, best_params, best_model_name, best_model = train_models()


# SIDEBAR BUTTONS

st.sidebar.title("Navigation")

# SIDEBAR NAVIGATION

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dataset Overview",
        "EDA & Visualization",
        "Machine Learning Models",
        "Best Model Result",
        "Result Interpretation"
    ]
)

# DATASET OVERVIEW

if page == "Dataset Overview":

    st.header("Information about the Dataset")

    st.subheader("About the Dataset")

    st.write("""
    The Iranian Telecom Customer Churn dataset is used to predict whether 
    a telecom customer is likely to leave the company or continue using the service.

    The target variable is **Churn**:
    - `0` means the customer did not churn.
    - `1` means the customer churned.

    This is a **binary classification problem**.
    """)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write("Number of Rows:", df.shape[0])
    st.write("Number of Columns:", df.shape[1])

    st.subheader("Dataset Columns")
    st.write(df.columns.tolist())

    st.subheader("Data Types")
    st.write(df.dtypes)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())


# EDA & VISUALIZATION
if page == "EDA & Visualization":

    st.header("Exploratory Data Analysis")

    st.subheader("Churn Distribution")

    fig1, ax1 = plt.subplots()
    sns.countplot(x="Churn", data=df, ax=ax1)
    ax1.set_title("Churn Distribution")
    st.pyplot(fig1)

    st.write("""
    This chart shows the distribution of customers who churned and customers 
    who did not churn.
    """)

    if "Age" in df.columns:
        st.subheader("Age vs Churn")

        fig2, ax2 = plt.subplots(figsize=(12, 5))
        sns.countplot(x="Age", hue="Churn", data=df, ax=ax2)
        ax2.set_title("Age vs Churn")
        plt.xticks(rotation=90)
        st.pyplot(fig2)

    if "Customer Value" in df.columns:
        st.subheader("Customer Value Distribution by Churn")

        fig3, ax3 = plt.subplots()
        sns.histplot(data=df, x="Customer Value", hue="Churn", kde=True, ax=ax3)
        ax3.set_title("Customer Value Distribution by Churn")
        st.pyplot(fig3)

    st.subheader("Correlation Heatmap")

    numeric_df = df.select_dtypes(include=["int64", "float64"])

    fig4, ax4 = plt.subplots(figsize=(12, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax4)
    ax4.set_title("Correlation Heatmap")
    st.pyplot(fig4)

# MACHINE LEARNING MODELS
if page == "Machine Learning Models":

    st.header("Machine Learning Model Results")

    st.subheader("All Model Results Summary")
    st.dataframe(results_df)

    st.write("""
    The table above compares all models using **Accuracy** and **ROC-AUC**.

    - **Accuracy** shows the percentage of correct predictions.
    - **ROC-AUC** shows how well the model separates churn customers from non-churn customers.
    - For churn prediction, ROC-AUC is very important because we want the model to correctly identify customers likely to leave.
    """)

    st.header("Select Individual Model Result")

    selected_model = st.selectbox(
        "Choose a model to view its result and interpretation",
        [
            "Logistic Regression",
            "Random Forest",
            "Gradient Boosting",
            "Support Vector Machine",
            "K-Nearest Neighbors",
            "XGBoost"
        ]
    )

    model = best_models[selected_model]

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    st.subheader(selected_model)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", round(accuracy, 4))

    with col2:
        st.metric("ROC-AUC", round(roc_auc, 4))

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"Confusion Matrix - {selected_model}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    st.subheader("Model Interpretation")

    if selected_model == "Logistic Regression":
        st.info("""
        Logistic Regression achieved good overall accuracy, but its recall for churn customers is low.
        This means it correctly identifies many customers who did not churn, but it misses many customers who actually churned.

        For this dataset, Logistic Regression is useful as a simple baseline model, but it is not the best model for detecting churn customers.
        """)

    elif selected_model == "Random Forest":
        st.info("""
        Random Forest performed very well on this dataset with strong accuracy and ROC-AUC.
        It captured more churn customers than Logistic Regression and gave a better balance between precision and recall.

        This means Random Forest is good for identifying customers likely to leave and can support customer retention decisions.
        """)

    elif selected_model == "Gradient Boosting":
        st.info("""
        Gradient Boosting also performed very strongly.
        It improved churn detection by learning from previous model errors step by step.

        Its recall and F1-score for churn customers show that it is effective in identifying high-risk customers.
        """)

    elif selected_model == "Support Vector Machine":
        st.info("""
        Support Vector Machine produced strong ROC-AUC and accuracy.
        However, its recall for churn customers is lower than Random Forest, Gradient Boosting, and XGBoost.

        This means it is good at separating the classes generally, but it may still miss some customers who are likely to churn.
        """)

    elif selected_model == "K-Nearest Neighbors":
        st.info("""
        K-Nearest Neighbors performed well, especially compared to Logistic Regression.
        It identifies churn customers based on similarity between customers.

        However, because KNN depends on distance, it may not perform as strongly as tree-based models when the dataset has complex customer behavior patterns.
        """)

    elif selected_model == "XGBoost":
        st.success("""
        XGBoost is the best-performing model based on the results.
        It achieved the highest accuracy and ROC-AUC score, with strong precision, recall, and F1-score for churn customers.

        This means XGBoost is the most suitable model for this Iranian Telecom Customer Churn dataset.
        It should be used to identify high-risk customers and support customer retention strategies.
        """)


# BEST MODEL RESULT

if page == "Best Model Result":

    st.header("Best Model Result")

    st.subheader("Best Performing Model")
    st.success(best_model_name)

    st.subheader("All Model Results")
    st.dataframe(results_df)

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    st.subheader("Best Model Accuracy")
    st.write(accuracy_score(y_test, y_pred))

    st.subheader("Best Model ROC-AUC")
    st.write(roc_auc_score(y_test, y_prob))

    st.subheader("Best Model Classification Report")
    st.text(classification_report(y_test, y_pred))

    st.subheader("Best Model Interpretation")

    st.write(f"""
    The best model is **{best_model_name}** because it achieved the highest ROC-AUC score.

    This means the model is the strongest at separating customers who are likely to churn 
    from customers who are likely to stay.

    In this dataset, the best model should be used by the telecom company to identify 
    high-risk customers early and apply customer retention strategies before they leave.
    """)

# RESULT INTERPRETATION

if page == "Result Interpretation":

    st.header("Result Interpretation Based on the Dataset")

    st.subheader("Best Model Interpretation")

    st.write(f"""
    The best-performing model for this dataset is **{best_model_name}**.

    This means the model performed better than the other models in separating 
    customers who are likely to churn from customers who are likely to stay.
    """)

    st.subheader("Business Meaning")

    st.write("""
    In a telecom company, customer churn means losing customers.

    A good churn prediction model helps the company identify customers who are 
    likely to leave before they actually leave.
    """)

    st.subheader("Important Business Insights")

    st.write("""
    - Customers predicted as churn are high-risk customers.
    - These customers should be targeted with special retention strategies.
    - The company can offer discounts, better customer support, loyalty rewards, 
      or personalized offers.
    - False negatives are risky because they represent customers who may leave 
      without the company knowing.
    """)

    st.subheader("Final Conclusion")

    st.success(f"""
    The {best_model_name} model is recommended as the best model for predicting 
    customer churn in this dataset.

    The model can help the telecom company reduce customer loss, improve customer 
    retention, and make better business decisions.
    """)