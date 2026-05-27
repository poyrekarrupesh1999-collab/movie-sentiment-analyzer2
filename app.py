import streamlit as st
import pickle
import os

# Setup Page Config
st.set_page_config(page_title="IMDB Sentiment Analyzer", page_icon="🎬")

st.title("🎬 IMDB Sentiment Analyzer")
st.write("Discover whether a movie review is leaning positive or negative.")

# Automatically find the exact folder where app.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")

# Safe model loading using absolute paths
def load_models():
    with open(MODEL_PATH, "rb") as model_file:
        model = pickle.load(model_file)
    with open(VECTORIZER_PATH, "rb") as vectorizer_file:
        tfidf = pickle.load(vectorizer_file)
    return model, tfidf

model, tfidf = load_models()

# User text input
review = st.text_area(
    "Enter Movie Review", 
    placeholder="e.g., 'This film was an absolute masterpiece with brilliant acting!'"
)

if st.button("Predict"):
    if not review.strip():
        st.warning("Please enter a review before predicting! ✍️")
    else:
        with st.spinner("Analyzing cinematic intelligence..."):
            # Vectorize the input text
            vector = tfidf.transform([review])
            
            # Get prediction and probabilities
            prediction = model.predict(vector)[0]
            probabilities = model.predict_proba(vector)[0]
            confidence = max(probabilities) * 100
            
            # Display the final results
            if prediction == 1:
                st.success("**Positive Review 🎉**")
                st.info(f"Model Confidence: {confidence:.2f}%")
            else:
                st.error("**Note: Negative Review 📉**")
                st.info(f"Model Confidence: {confidence:.2f}%")

