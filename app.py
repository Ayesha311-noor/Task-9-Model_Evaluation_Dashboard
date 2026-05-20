import os
import streamlit as st
import pandas as pd
from utils import (
    load_default_data, 
    train_and_evaluate, 
    plot_metrics_comparison, 
    plot_confusion_matrix, 
    plot_roc_curves
)

# Page configuration
st.set_page_config(page_title="Model Evaluation Dashboard", layout="wide")

st.title("📊 Model Evaluation & Performance Dashboard")
st.markdown("Compare Classifier performance across standard evaluation metrics like Accuracy, Precision, Recall, and F1-score.")

# Sidebar Configuration Layout
with st.sidebar:
    st.header("⚙️ Dashboard Settings")
    
    # Dataset Selection / Upload
    uploaded_file = st.file_uploader("Upload custom CSV text dataset", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("Custom dataset loaded successfully!")
        cols = df.columns.tolist()
        text_col = st.selectbox("Select Text/Feature Column", options=cols)
        label_col = st.selectbox("Select Target/Label Column", options=cols)
    else:
        st.info("Using built-in Synthetic Classification Dataset.")
        df = load_default_data()
        text_col, label_col = "text", "label"
        
    st.markdown("---")
    st.write("**Models to Evaluate:**")
    st.caption("• Logistic Regression\n• Support Vector Machine (SVM)\n• Multinomial Naive Bayes")
    
    # Run evaluation trigger button
    run_evaluation = st.button("🚀 Train & Evaluate Models", type="primary")
    
    st.markdown("---")
    st.header("💾 Download Components")
    
    # Download Vectorizer option
    vec_path = os.path.join("models", "tfidf_vectorizer.pkl")
    if os.path.exists(vec_path):
        with open(vec_path, "rb") as f:
            st.download_button(
                label="📥 Download TF-IDF Vectorizer",
                data=f,
                file_name="tfidf_vectorizer.pkl",
                mime="application/octet-stream"
            )

# Initialize workspace with safe default dataset on the very first run
if 'metrics_df' not in st.session_state:
    with st.spinner("Initializing workspace with default dataset..."):
        default_df = load_default_data()
        metrics_df, detailed_data = train_and_evaluate(default_df, "text", "label")
        st.session_state.metrics_df = metrics_df
        st.session_state.detailed_data = detailed_data

# Process custom file only when the user explicitly triggers evaluation
if run_evaluation:
    with st.spinner("Processing custom dataset and training models..."):
        try:
            metrics_df, detailed_data = train_and_evaluate(df, text_col, label_col)
            st.session_state.metrics_df = metrics_df
            st.session_state.detailed_data = detailed_data
            st.success("Evaluation complete! Models saved to workspace.")
            st.rerun() # Refresh to update sidebar download buttons
        except Exception as e:
            st.error(f"⚠️ Configuration Error: {str(e)}")
            st.info("Tip: Make sure you selected the correct Text and Label columns, and that your CSV contains valid data lines.")
            st.stop()

metrics_df = st.session_state.metrics_df
detailed_data = st.session_state.detailed_data

# Main Panel Visualizations Layout
col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("📈 Overall Metrics Comparison")
    plotly_fig = plot_metrics_comparison(metrics_df)
    st.plotly_chart(plotly_fig, use_container_width=True)

with col2:
    st.subheader("📋 Performance Summary Table")
    formatted_df = metrics_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
        formatted_df[col] = (formatted_df[col] * 100).map("{:.1f}%".format)
        
    st.dataframe(formatted_df, use_container_width=True, hide_index=True)
    
    # CSV Download feature
    csv_data = metrics_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Metrics Summary as CSV",
        data=csv_data,
        file_name="model_performance_metrics.csv",
        mime="text/csv"
    )

st.markdown("---")

# Per Model Dropdown Insights Section
st.subheader("🔍 Deep Dive Per Model")
selected_model = st.selectbox("Select an individual model for deep diagnostics:", options=metrics_df["Model"].tolist())

model_row = metrics_df[metrics_df["Model"] == selected_model].iloc[0]

# Metrics Breakdown Cards and Model Downloader
card1, card2, card3, card4 = st.columns(4)
card1.metric("Accuracy", f"{model_row['Accuracy']*100:.1f}%")
card2.metric("Precision", f"{model_row['Precision']*100:.1f}%")
card3.metric("Recall", f"{model_row['Recall']*100:.1f}%")
card4.metric("F1-Score", f"{model_row['F1-Score']*100:.1f}%")

# Binary Download Button for the currently selected model
file_name_mapping = selected_model.lower().replace(" ", "_") + ".pkl"
model_file_path = os.path.join("models", file_name_mapping)

if os.path.exists(model_file_path):
    with open(model_file_path, "rb") as f:
        st.download_button(
            label=f"📦 Download Selected {selected_model} Model (.pkl)",
            data=f,
            file_name=file_name_mapping,
            mime="application/octet-stream",
            key="model_download_btn"
        )

st.write("")

col_left, col_right = st.columns(2)

with col_left:
    st.write(f"**Confusion Matrix ({selected_model})**")
    cm_fig = plot_confusion_matrix(detailed_data[selected_model]["confusion_matrix"])
    st.pyplot(cm_fig)

with col_right:
    st.write("**Comparative ROC Curve**")
    roc_fig = plot_roc_curves(detailed_data)
    st.pyplot(roc_fig)