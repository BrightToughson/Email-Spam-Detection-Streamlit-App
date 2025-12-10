
import streamlit as st
import joblib
import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK data if not already present
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')

# Define the transform_text function (must be identical to the one used for training)
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    ps = PorterStemmer()
    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

# ----------------------------
# 1️⃣ Load Model & Vectorizer
# ----------------------------
model = joblib.load("spam_classifier_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ----------------------------
# 2️⃣ Streamlit UI
# ----------------------------
st.title("📩 SMS Spam Detection App")
st.write("Enter an SMS message below to check if it's SPAM or HAM")

user_input = st.text_area("✍️ Type your message here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        # Preprocess the user input
        transformed_sms = transform_text(user_input)
        # Vectorize the transformed text
        vector_input = vectorizer.transform([transformed_sms])
        # Make prediction
        prediction = model.predict(vector_input)[0]
        result = "🚫 SPAM" if prediction == 1 else "✔️ HAM (Not Spam)"
        st.subheader(f"Result: **{result}**")
