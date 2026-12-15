import re
from pathlib import Path
import joblib
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI-Powered Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# Look for sentiment_model.pkl or sentiment_pipeline.pkl
MODEL_PATH = Path(__file__).parent / "models" / "sentiment_model.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = Path(__file__).parent / "models" / "sentiment_pipeline.pkl"


@st.cache_resource
def load_model():
    """Load the saved sentiment analysis pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Please run the notebook or train script first."
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


def clean_text(text):
    """Clean review text using standard preprocessing."""
    text = str(text).lower()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z'\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


st.title("💬 AI-Powered Sentiment Analysis System")

st.write(
    "Analyze customer reviews using machine learning "
    "and identify whether the sentiment is **Positive**, "
    "**Negative**, or **Neutral**."
)

st.divider()

# Quick test samples from the dataset
st.subheader("Try a Sample Review")
col1, col2, col3 = st.columns(3)

sample_choice = ""
if col1.button("🟢 Positive Sample"):
    sample_choice = "This product exceeded my expectations in several ways. It has been a good experience so far."
if col2.button("🔴 Negative Sample"):
    sample_choice = "The item is uncomfortable to use and poorly designed. I would not buy it again."
if col3.button("🟡 Neutral Sample"):
    sample_choice = "The store offers standard and express delivery options. This is simply what I observed during normal use."

st.subheader("Enter Your Review")

review = st.text_area(
    "Customer Review",
    value=sample_choice,
    placeholder="Type or paste your customer review here...",
    height=120
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):

    if not review.strip():
        st.warning("Please enter a review before analyzing.")

    else:
        cleaned_review = clean_text(review)

        if not cleaned_review:
            st.warning("Please enter a review containing valid text.")

        else:
            try:
                prediction = model.predict([cleaned_review])[0]
                sentiment = str(prediction).strip().capitalize()

                st.divider()
                st.subheader("Sentiment Analysis Result")

                if sentiment == "Positive":
                    st.success("😊 Sentiment: **Positive**")
                elif sentiment == "Negative":
                    st.error("😞 Sentiment: **Negative**")
                elif sentiment == "Neutral":
                    st.info("😐 Sentiment: **Neutral**")
                else:
                    st.write(f"Predicted Sentiment: **{sentiment}**")

                # Show Confidence & Class Probabilities
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([cleaned_review])[0]
                    classes = model.classes_
                    top_confidence = float(max(probabilities)) * 100

                    st.write(f"**Confidence Score:** `{top_confidence:.1f}%`")

                    # Probability breakdown bar chart
                    prob_dict = {str(c).capitalize(): float(p * 100) for c, p in zip(classes, probabilities)}
                    prob_df = pd.DataFrame(list(prob_dict.items()), columns=["Sentiment", "Confidence (%)"])
                    st.bar_chart(prob_df.set_index("Sentiment"))

            except Exception as error:
                st.error(f"An error occurred while analyzing the review: {error}")

st.divider()
st.caption("AI-Powered Sentiment Analysis System • Developed using Python, Scikit-learn, and Streamlit.")