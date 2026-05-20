import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc

def load_default_data():
    """Generates a synthetic Fake News/Spam detection dataset for immediate testing."""
    np.random.seed(42)
    vocab = ['urgent', 'win', 'money', 'verify', 'account', 'free', 'prize', 'meeting', 'project', 'schedule', 'report']
    
    texts = []
    labels = []
    for _ in range(500):
        spam_words = np.random.choice(vocab, size=np.random.randint(3, 8))
        texts.append(" ".join(spam_words) + " click link for offer")
        labels.append(1)
        
        real_words = np.random.choice(vocab[7:], size=np.random.randint(4, 9))
        texts.append("Please find the attached " + " ".join(real_words))
        labels.append(0)
        
    return pd.DataFrame({'text': texts, 'label': labels})

def train_and_evaluate(df, text_col, label_col):
    """Trains models, saves them permanently into the models/ folder, and returns metrics."""
    
    # Drop any rows where text or label is missing/NaN
    df = df.dropna(subset=[text_col, label_col]).copy()
    
    if len(df) < 10:
        raise ValueError(f"Dataset contains too few valid rows ({len(df)}). Please provide a dataset with more samples.")
        
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col].astype(str), df[label_col], test_size=0.2, random_state=42, stratify=df[label_col]
    )
    
    vectorizer = TfidfVectorizer(max_features=2500)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Ensure the 'models/' directory exists locally
    MODEL_DIR = "models"
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save the vectorizer permanently (crucial for preprocessing fresh deployment inputs later)
    with open(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Naive Bayes": MultinomialNB()
    }
    
    metrics_summary = []
    detailed_data = {}
    
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        
        # Save each trained model to the models/ directory as a .pkl file
        file_friendly_name = name.lower().replace(" ", "_") + ".pkl"
        with open(os.path.join(MODEL_DIR, file_friendly_name), "wb") as f:
            pickle.dump(model, f)
        
        y_prob = model.predict_proba(X_test_vec)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        metrics_summary.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1
        })
        
        detailed_data[name] = {
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "confusion_matrix": cm
        }
        
    return pd.DataFrame(metrics_summary), detailed_data

def plot_metrics_comparison(metrics_df):
    """Generates an interactive side-by-side grouped bar chart using Plotly."""
    fig = go.Figure()
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    
    for metric in metrics:
        fig.add_trace(go.Bar(
            name=metric,
            x=metrics_df["Model"],
            y=metrics_df[metric],
            text=np.round(metrics_df[metric] * 100, 1).astype(str) + '%',
            textposition='auto'
        ))
        
    fig.update_layout(
        barmode='group',
        yaxis=dict(title="Score", tickformat=".0%"),
        xaxis=dict(title="Machine Learning Models"),
        legend_title="Evaluation Metrics",
        margin=dict(l=20, r=20, t=20, b=20),
        height=400
    )
    return fig

def plot_confusion_matrix(cm):
    """Creates a stylized confusion matrix heatmap using Seaborn."""
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Negative (0)", "Positive (1)"],
                yticklabels=["Negative (0)", "Positive (1)"], ax=ax)
    ax.set_ylabel('Actual Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    return fig

def plot_roc_curves(detailed_data):
    """Plots combined ROC Curves for all evaluated models."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    
    for name, data in detailed_data.items():
        fpr, tpr, _ = roc_curve(data["y_test"], data["y_prob"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})', lw=2)
        
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig