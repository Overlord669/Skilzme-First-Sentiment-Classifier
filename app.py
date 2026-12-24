
import streamlit as st
import joblib
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="NeuroNLP | Sentiment Intelligence",
    page_icon="🎬",
    layout="wide"
)

# Custom styling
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


# Load model once
@st.cache_resource
def load_model():
    return joblib.load("sentiment_pipeline.joblib")


sentiment_pipeline = load_model()


# Header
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
    "to classify movie reviews as Positive or Negative."
)


# Model information
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", "89.58%")

with col2:
    st.metric("Model Type", "Logistic Regression")

with col3:
    st.metric("Feature Extraction", "TF-IDF")


st.divider()


# Application tabs
single_tab, batch_tab = st.tabs([
    "✍️ Single Review Analysis",
    "📁 Batch CSV Analysis"
])


# SINGLE REVIEW
with single_tab:

    st.subheader("Analyze a Movie Review")

    review = st.text_area(
        "Enter your movie review below:",
        placeholder="Example: This movie was amazing, entertaining and beautifully directed...",
        height=150
    )

    if st.button("Analyze Sentiment", use_container_width=True):

        if not review.strip():
            st.warning("Please enter a review before analyzing.")

        elif len(review.split()) < 3:
            st.warning("Please enter a review containing at least 3 words.")

        else:

            prediction = sentiment_pipeline.predict([review])[0]

            probabilities = sentiment_pipeline.predict_proba([review])[0]

            confidence = max(probabilities) * 100

            sentiment = "Positive" if prediction == 1 else "Negative"

            st.subheader("Analysis Result")

            if sentiment == "Positive":

                st.markdown(
                    f"""
                    <div class="result-card positive">
                        <h2>😊 POSITIVE SENTIMENT</h2>
                        <h3>Confidence: {confidence:.2f}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="result-card negative">
                        <h2>😞 NEGATIVE SENTIMENT</h2>
                        <h3>Confidence: {confidence:.2f}%</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


# BATCH ANALYSIS
with batch_tab:

    st.subheader("Analyze Multiple Movie Reviews")

    st.write("Upload a CSV file containing movie reviews.")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.error("The uploaded CSV file is empty.")

            else:

                text_column = st.selectbox(
                    "Select the review column:",
                    df.columns
                )

                if st.button("Analyze All Reviews"):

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
                            "Positive" if p == 1 else "Negative"
                            for p in predictions
                        ]

                        results.loc[valid_reviews, "Confidence"] = [
                            round(max(prob) * 100, 2)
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

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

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


# Footer
st.divider()

st.markdown(
    "<center>NeuroNLP | Built with Python, Scikit-learn and Streamlit</center>",
    unsafe_allow_html=True
)
