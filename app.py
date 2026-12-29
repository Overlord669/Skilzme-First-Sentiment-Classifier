import streamlit as st
import joblib
import pandas as pd
from transformers import pipeline

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="NeuroNLP | Sentiment Intelligence",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #2563eb;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
.result-card {
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    margin-top: 15px;
}
.positive {
    background-color: #dcfce7;
    color: #166534;
}
.negative {
    background-color: #fee2e2;
    color: #991b1b;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# LOAD MODELS ONCE
# ---------------------------------------------------------
@st.cache_resource
def load_custom_model():
    return joblib.load("sentiment_pipeline.joblib")


@st.cache_resource
def load_transformer_model():
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    return pipeline(
        task="sentiment-analysis",
        model=model_name,
        tokenizer=model_name
    )


sentiment_pipeline = load_custom_model()


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def get_custom_prediction(review):
    """Return the custom model's sentiment and confidence."""
    prediction = sentiment_pipeline.predict([review])[0]
    probabilities = sentiment_pipeline.predict_proba([review])[0]

    # The original project uses 1 for Positive and 0 for Negative.
    # This also supports string labels if the saved model uses them.
    if str(prediction).strip().lower() in ("1", "positive"):
        sentiment = "Positive"
    elif str(prediction).strip().lower() in ("0", "negative"):
        sentiment = "Negative"
    else:
        sentiment = str(prediction).capitalize()

    confidence = float(max(probabilities)) * 100
    return sentiment, confidence


def get_transformer_prediction(review):
    """Return DistilBERT's sentiment and confidence."""
    transformer = load_transformer_model()

    # truncation=True prevents very long reviews from exceeding
    # the transformer's supported input length.
    result = transformer(
        review,
        truncation=True,
        max_length=512
    )[0]

    sentiment = "Positive" if result["label"].upper() == "POSITIVE" else "Negative"
    confidence = float(result["score"]) * 100
    return sentiment, confidence


def show_result_card(sentiment, confidence):
    """Display a consistent sentiment result card."""
    if sentiment == "Positive":
        css_class = "positive"
        heading = "😊 POSITIVE SENTIMENT"
    else:
        css_class = "negative"
        heading = "😞 NEGATIVE SENTIMENT"

    st.markdown(
        f"""
        <div class="result-card {css_class}">
            <h2>{heading}</h2>
            <h3>Confidence: {confidence:.2f}%</h3>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(
    '<div class="main-title">🎬 NeuroNLP</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Movie Review Sentiment Analysis</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "NeuroNLP uses Natural Language Processing and Machine Learning "
    "to classify movie reviews as Positive or Negative. You can also "
    "compare a custom TF-IDF + Logistic Regression model with a "
    "pre-trained DistilBERT transformer."
)


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Baseline Accuracy (Week 2)", "89.58%")

with col2:
    st.metric("Custom Model", "Logistic Regression")

with col3:
    st.metric("Feature Extraction", "TF-IDF")


st.divider()


# ---------------------------------------------------------
# APPLICATION TABS
# ---------------------------------------------------------
single_tab, batch_tab, compare_tab = st.tabs([
    "✍️ Single Review Analysis",
    "📁 Batch CSV Analysis",
    "⚖️ Compare Models"
])


# ---------------------------------------------------------
# SINGLE REVIEW ANALYSIS
# ---------------------------------------------------------
with single_tab:
    st.subheader("Analyze a Movie Review")

    review = st.text_area(
        "Enter your movie review below:",
        placeholder="Example: This movie was amazing, entertaining and beautifully directed...",
        height=150,
        key="single_review"
    )

    if st.button("Analyze Sentiment", use_container_width=True, key="single_analyze"):
        if not review.strip():
            st.warning("Please enter a review before analyzing.")

        elif len(review.split()) < 3:
            st.warning("Please enter a review containing at least 3 words.")

        else:
            prediction, confidence = get_custom_prediction(review)

            st.subheader("Analysis Result")
            show_result_card(prediction, confidence)


# ---------------------------------------------------------
# BATCH CSV ANALYSIS
# ---------------------------------------------------------
with batch_tab:
    st.subheader("Analyze Multiple Movie Reviews")
    st.write("Upload a CSV file containing movie reviews.")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="batch_csv"
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.error("The uploaded CSV file is empty.")

            else:
                text_column = st.selectbox(
                    "Select the review column:",
                    df.columns,
                    key="batch_text_column"
                )

                if st.button("Analyze All Reviews", key="batch_analyze"):
                    results = df.copy()
                    reviews = results[text_column].fillna("").astype(str)
                    valid_reviews = reviews.str.strip().ne("")

                    results["Sentiment"] = "Not analyzed"
                    results["Confidence"] = None

                    if valid_reviews.any():
                        valid_texts = reviews[valid_reviews].tolist()

                        predictions = sentiment_pipeline.predict(valid_texts)
                        probabilities = sentiment_pipeline.predict_proba(valid_texts)

                        results.loc[valid_reviews, "Sentiment"] = [
                            "Positive" if str(p).strip().lower() in ("1", "positive")
                            else "Negative"
                            for p in predictions
                        ]

                        results.loc[valid_reviews, "Confidence"] = [
                            round(float(max(prob)) * 100, 2)
                            for prob in probabilities
                        ]

                    positive = (results["Sentiment"] == "Positive").sum()
                    negative = (results["Sentiment"] == "Negative").sum()

                    st.subheader("Analysis Summary")
                    c1, c2, c3 = st.columns(3)

                    with c1:
                        st.metric("Total Reviews", len(results))

                    with c2:
                        st.metric("Positive Reviews", positive)

                    with c3:
                        st.metric("Negative Reviews", negative)

                    st.subheader("Sentiment Results")
                    st.dataframe(results, use_container_width=True)

                    st.subheader("Sentiment Distribution")
                    chart_data = pd.DataFrame({
                        "Sentiment": ["Positive", "Negative"],
                        "Count": [positive, negative]
                    })

                    st.bar_chart(
                        chart_data,
                        x="Sentiment",
                        y="Count"
                    )

                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Analysis Results",
                        data=csv,
                        file_name="NeuroNLP_Sentiment_Results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV contains no data.")

        except Exception as e:
            st.error(f"Unable to process this file: {e}")


# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------
with compare_tab:
    st.subheader("Compare Custom Model with DistilBERT")

    st.write(
        "Enter one movie review to see how your custom "
        "TF-IDF + Logistic Regression model compares with "
        "the pre-trained Hugging Face DistilBERT model."
    )

    comparison_review = st.text_area(
        "Enter a review to compare:",
        placeholder="Example: The story was engaging, the acting was excellent, and I loved this movie.",
        height=150,
        key="comparison_review"
    )

    if st.button(
        "Compare Models",
        use_container_width=True,
        key="compare_models"
    ):
        if not comparison_review.strip():
            st.warning("Please enter a review before comparing the models.")

        elif len(comparison_review.split()) < 3:
            st.warning("Please enter a review containing at least 3 words.")

        else:
            try:
                with st.spinner("Running both models..."):
                    custom_sentiment, custom_confidence = get_custom_prediction(
                        comparison_review
                    )
                    transformer_sentiment, transformer_confidence = (
                        get_transformer_prediction(comparison_review)
                    )

                st.subheader("Side-by-side Results")

                custom_col, transformer_col = st.columns(2)

                with custom_col:
                    st.markdown("### Custom Model")
                    st.caption("TF-IDF + Logistic Regression")
                    show_result_card(custom_sentiment, custom_confidence)

                with transformer_col:
                    st.markdown("### Pre-trained Transformer")
                    st.caption("Hugging Face DistilBERT")
                    show_result_card(
                        transformer_sentiment,
                        transformer_confidence
                    )

                if custom_sentiment == transformer_sentiment:
                    st.success(
                        f"Both models agree: the review is {custom_sentiment.lower()}."
                    )
                else:
                    st.warning(
                        "The models disagree. This shows how different "
                        "approaches can interpret the same review differently."
                    )

            except Exception as e:
                st.error(
                    "The comparison could not be completed. "
                    f"Please check the model installation and try again. Details: {e}"
                )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()

st.markdown(
    "<center>NeuroNLP | Built with Python, Scikit-learn, Hugging Face and Streamlit</center>",
    unsafe_allow_html=True
)
