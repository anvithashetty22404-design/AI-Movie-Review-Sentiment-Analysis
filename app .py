

import streamlit as st
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = "anvitha-shetty/movie-review-distilbert-sentiment"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

st.title("AI-Powered Movie Review Sentiment Analysis")
st.write("Analyze multiple movie reviews at once.")

reviews_text = st.text_area(
    "Enter reviews (one review per line):",
    height=200,
    placeholder="The movie was amazing!\nThe story was boring."
)

if st.button("Analyze Reviews"):
    reviews = [r.strip() for r in reviews_text.splitlines() if r.strip()]

    if not reviews:
        st.warning("Please enter at least one review.")
    else:
        inputs = tokenizer(
            reviews,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)

        results = []

        for i, review in enumerate(reviews):
            prediction = predictions[i].item()
            confidence = probabilities[i][prediction].item() * 100

            results.append({
                "Review": review,
                "Sentiment": "Positive" if prediction == 1 else "Negative",
                "Confidence": f"{confidence:.2f}%"
            })

        st.subheader("Analysis Results")
        st.dataframe(pd.DataFrame(results), use_container_width=True)
        st.write(f"Total reviews analyzed: {len(reviews)}")

