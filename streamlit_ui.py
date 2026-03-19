# streamlit_ui.py
import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from textblob import TextBlob

# -----------------------------
# Load pre-trained model & encoder
# -----------------------------
# Make sure you have trained your model in Jupyter and saved it as:
# 'rf_model.pkl' and 'encoder.pkl'
with open("full_malicious_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# -----------------------------
# Helper Functions
# -----------------------------
def extract_features_from_post(post_text, device="Unknown", platform="Unknown"):
    """
    Extracts numeric and categorical features from a post.
    You can extend this function based on your feature engineering.
    """
    # Text-based feature: sentiment
    tb = TextBlob(post_text)
    polarity = tb.sentiment.polarity
    subjectivity = tb.sentiment.subjectivity

    # Example numeric feature: text length
    text_length = len(post_text)

    # Categorical features: device & platform
    cat_features = encoder.transform([[device, platform]]).toarray()

    # Combine all features
    features = [text_length, polarity, subjectivity]
    features.extend(cat_features[0])

    return features

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("Social Media Malicious Content Detection")

st.write("""
This tool predicts whether a post is likely **malicious/fake** or **legitimate**.
""")

# Tabs for Single vs Batch prediction
tab1, tab2 = st.tabs(["Single Post Prediction", "Batch CSV Prediction"])

# -----------------------------
# SINGLE POST PREDICTION
# -----------------------------
with tab1:
    st.subheader("Test a Single Post")
    post_text = st.text_area("Enter Post Content:")
    device = st.selectbox("Device:", ["Unknown", "iPhone", "Android", "Other"])
    platform = st.selectbox("Platform:", ["Unknown", "Mobile App", "Web", "Other"])

    if st.button("Predict Post"):
        if post_text.strip() == "":
            st.warning("Please enter post content!")
        else:
            features = extract_features_from_post(post_text, device, platform)
            prediction = model.predict([features])[0]
            probability = model.predict_proba([features])[0][1]

            if prediction == 1:
                st.error(f"⚠ This post is predicted as **Malicious/Fake** (Confidence: {probability:.2f})")
            else:
                st.success(f" This post is predicted as **Legitimate** (Confidence: {1-probability:.2f})")

# -----------------------------
# BATCH CSV PREDICTION
# -----------------------------
with tab2:
    st.subheader("Upload CSV of Posts")
    st.write("CSV should have columns: `content`, `device`, `platform`")
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        required_cols = ["content", "device", "platform"]
        if not all(col in df.columns for col in required_cols):
            st.error(f"CSV must contain columns: {required_cols}")
        else:
            predictions = []
            probabilities = []
            for _, row in df.iterrows():
                features = extract_features_from_post(row["content"], row["device"], row["platform"])
                pred = model.predict([features])[0]
                prob = model.predict_proba([features])[0][1]
                predictions.append(pred)
                probabilities.append(prob)

            df["prediction"] = predictions
            df["malicious_prob"] = probabilities
            st.write(df)
            st.download_button(
                "Download Predictions",
                df.to_csv(index=False).encode('utf-8'),
                "predictions.csv",
                "text/csv"
            )