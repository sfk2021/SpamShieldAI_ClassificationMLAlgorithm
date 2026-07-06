import streamlit as st
import joblib

st.set_page_config(
    page_title="SpamShieldAI",
    page_icon="📧",
    layout="wide"
)

model = joblib.load(
    "spam_classifier.pkl"
)

vectorizer = joblib.load(
    "vectorizer.pkl"
)

st.markdown("""
# 📧 SpamShieldAI

AI-Powered Email & SMS Spam Detection
""")

st.markdown("""
### About the App

SpamShieldAI uses Natural Language Processing (NLP) and Machine Learning to identify whether a message is Spam or Legitimate.
""")

st.markdown("""
### How It Works

1. Enter a message.
2. Click Analyze.
3. The AI predicts Spam or Not Spam.
""")

message = st.text_area(
    "Enter Message"
)

if st.button(
    "Analyze Message"
):

    transformed = vectorizer.transform(
        [message]
    )

    prediction = model.predict(
        transformed
    )[0]

    if prediction == 1:

        st.error(
            "🚨 Spam Detected"
        )

    else:

        st.success(
            "✅ Legitimate Message"
        )

st.markdown("""
### AI Model Information

Model: Multinomial Naive Bayes

Technique: TF-IDF Vectorization

Task: Text Classification

Framework: Scikit-Learn
""")