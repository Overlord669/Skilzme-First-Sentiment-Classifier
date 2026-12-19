# Movie Review Sentiment Analysis

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify IMDB movie reviews as either **Positive** or **Negative**.

The project was completed in two stages, progressing from a basic CountVectorizer model to an improved TF-IDF model with unigram and bigram features.

## Dataset

- **Dataset:** IMDB Dataset of 50K Movie Reviews
- **Total reviews:** 50,000
- **Positive reviews:** 25,000
- **Negative reviews:** 25,000
- **Training samples:** 40,000
- **Testing samples:** 10,000

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Natural Language Processing (NLP)
- Joblib

## Week 1: Initial Sentiment Classification Model

### Methodology

1. Loaded and explored the IMDB dataset.
2. Cleaned movie reviews by converting text to lowercase and removing HTML tags and punctuation.
3. Converted sentiment labels into numerical values.
4. Split the dataset into 80% training and 20% testing data.
5. Applied CountVectorizer with a maximum of 10,000 features.
6. Trained a Logistic Regression classifier.
7. Evaluated the model using accuracy, precision, recall, classification report, and confusion matrix.
8. Tested the model using custom movie reviews.

### Week 1 Results

- **Algorithm:** Logistic Regression
- **Feature Extraction:** CountVectorizer
- **Maximum Features:** 10,000
- **Test Accuracy:** 87.71%

## Week 2: Better Features and Honest Evaluation

The second stage focused on improving feature extraction, evaluating model performance more comprehensively, understanding model decisions, and saving the trained model for reuse.

### Methodology

1. Implemented TF-IDF (Term Frequency-Inverse Document Frequency).
2. Used unigram and bigram features with `ngram_range=(1, 2)`.
3. Trained an improved Logistic Regression classifier.
4. Evaluated the model using accuracy, precision, recall, and F1-score.
5. Examined the confusion matrix and classification report.
6. Investigated positive and negative feature coefficients.
7. Analyzed individual word and phrase contributions to model predictions.
8. Built and saved a complete Scikit-learn pipeline using Joblib.
9. Reloaded the saved pipeline and tested it with new movie reviews.

### Week 2 Model Configuration

- **Feature Extraction:** TF-IDF
- **N-grams:** Unigrams and Bigrams
- **Maximum Features:** 10,000
- **Classifier:** Logistic Regression
- **Maximum Iterations:** 1,000

### Week 2 Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 89.58% |
| Precision | 88.76% |
| Recall | 90.64% |
| F1-Score | 89.69% |

The improved model achieved 89.58% accuracy, compared with 87.71% in Week 1.

## Model Interpretation and Observations

Feature analysis showed that words such as `excellent`, `great`, and `wonderful` strongly influenced positive predictions, while words such as `worst`, `bad`, and `awful` strongly influenced negative predictions.

One interesting example was the review:

**"Not bad at all."**

The model classified this review as negative, despite recognizing the positive phrase "not bad".

This demonstrated a limitation in how the classifier interprets negation and context, highlighting why honest model evaluation is important.

## Saved Model

The trained Week 2 sentiment pipeline was saved as:

`sentiment_pipeline.joblib`

The pipeline combines TF-IDF feature extraction and Logistic Regression, making it possible to reload the trained model and generate predictions without manually repeating the training process.

### Loading the Saved Model

```python
import joblib

loaded_pipeline = joblib.load("sentiment_pipeline.joblib")

reviews = [
    "This movie was fantastic and enjoyable.",
    "The film was terrible and boring."
]

predictions = loaded_pipeline.predict(reviews)

for review, prediction in zip(reviews, predictions):
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(review, "->", sentiment)
```

## Repository Structure

```text
Skilzme-First-Sentiment-Classifier/
│
├── README.md
├── Skilzme_First_Sentiment_Classifier.ipynb
└── sentiment_pipeline.joblib
```

## Conclusion

This project provided practical experience in NLP, text preprocessing, feature extraction, machine learning, model evaluation, feature interpretation, and model deployment preparation.

The progression from CountVectorizer to TF-IDF demonstrated how improved feature representation can enhance sentiment classification performance.

**Week 1 Accuracy:** 87.71%

**Week 2 Accuracy:** 89.58%
