import streamlit as st
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.preprocess import clean_text

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI-Powered Social Media Fake News Classification",
    page_icon="📰",
    layout="centered"
)

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    tfidf = pickle.load(open("models/tfidf.pkl", "rb"))
    xgb = pickle.load(open("models/xgb_model.pkl", "rb"))
    svm = pickle.load(open("models/svm_model.pkl", "rb"))
    tokenizer = pickle.load(open("models/tokenizer.pkl", "rb"))
    lstm = load_model("models/lstm_model.h5")
    return tfidf, xgb, svm, tokenizer, lstm

tfidf, xgb, svm, tokenizer, lstm = load_models()

# ---------------- TITLE ----------------
st.markdown(
    """
    <h1 style='text-align:center;'>📰 AI-Powered Social Media Fake News Classification</h1>
    <p style='text-align:center; color:gray;'>
    XGBoost • SVM • LSTM • Ensemble Learning
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# ---------------- INPUT ----------------
st.subheader("🔍 Enter News Text")
text = st.text_area(
    "Paste a news article or social media post:",
    height=220
)

# ---------------- PREDICTION ----------------
if st.button("🚀 Analyze News"):
    if text.strip() == "":
        st.warning("Please enter news text.")
    else:
        cleaned = clean_text(text)
        vec = tfidf.transform([cleaned])

        # XGBoost
        xgb_prob = xgb.predict_proba(vec)[0][1] * 100

        # SVM
        svm_prob = svm.predict_proba(vec)[0][1] * 100

        # LSTM
        seq = tokenizer.texts_to_sequences([cleaned])
        pad = pad_sequences(seq, maxlen=300)
        lstm_prob = lstm.predict(pad)[0][0] * 100

        # Ensemble (weights sum to 1)
        ensemble_prob = (
            0.3 * xgb_prob +
            0.3 * svm_prob +
            0.4 * lstm_prob
        )
        ensemble_prob = min(ensemble_prob, 100)

        # ---------------- DISPLAY ----------------
        st.markdown("## 📊 Model-wise Prediction Probabilities")

        c1, c2, c3 = st.columns(3)
        c1.metric("🌲 XGBoost", f"{xgb_prob:.2f}%")
        c2.metric("🧠 SVM", f"{svm_prob:.2f}%")
        c3.metric("🔁 LSTM", f"{lstm_prob:.2f}%")

        st.markdown("---")
        st.subheader("🔗 Ensemble Result")
        st.metric("Ensemble Confidence (Fake)", f"{ensemble_prob:.2f}%")

        if ensemble_prob >= 65:
            st.error("🚨 FINAL PREDICTION: FAKE NEWS")
        else:
            st.success("✅ FINAL PREDICTION: REAL NEWS")

        st.markdown(
            """
            <hr>
            <p style='font-size:13px; color:gray;'>
            ⚠️ Prediction is based on textual patterns and does not verify factual correctness.
            </p>
            """,
            unsafe_allow_html=True
        )
