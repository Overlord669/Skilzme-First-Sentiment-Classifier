# Movie Review Sentiment Analysis

## Project Overview
This project uses Natural Language Processing (NLP) and Machine Learning to classify movie reviews as either positive or negative.

## Dataset
- Dataset: IMDB Dataset of 50K Movie Reviews
- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Methodology
1. Loaded and explored the IMDB dataset.
2. Cleaned text by converting it to lowercase and removing HTML tags and punctuation.
3. Converted sentiment labels into numerical values.
4. Split the dataset into 80% training and 20% testing.
5. Applied CountVectorizer with a maximum of 10,000 features.
6. Trained a Logistic Regression model.
7. Evaluated the model using accuracy, classification report, and confusion matrix.
8. Tested the model using five custom movie reviews.

## Model Performance
- Algorithm: Logistic Regression
- Feature Extraction: CountVectorizer
- Maximum Features: 10,000
- Training Samples: 40,000
- Testing Samples: 10,000
- Test Accuracy: **87.71%**

## Key Observation
The model achieved 87.71% test accuracy, exceeding the target of 85%.

During custom testing, it misclassified "Not bad at all" as negative, demonstrating a limitation in understanding negation and context.

## Conclusion
This project provided practical experience in text preprocessing, feature extraction, model training, and evaluation using machine learning techniques.