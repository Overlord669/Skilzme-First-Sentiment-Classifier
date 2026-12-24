 
# 🎬 NeuroNLP: Sentiment Analyzer

**An intelligent movie review sentiment analysis application powered by Natural Language Processing and Machine Learning.**

## Project Overview

NeuroNLP is a Streamlit-based web application that analyses movie reviews and classifies them as either Positive or Negative.

The application uses a trained Logistic Regression model with TF-IDF feature extraction to perform sentiment classification.

It supports both individual review analysis and batch processing of multiple reviews through CSV uploads.

## Features

- Single movie review sentiment analysis.
- Positive and Negative sentiment classification.
- Prediction confidence scores.
- Batch analysis of multiple reviews using CSV files.
- Automatic review column selection.
- Sentiment distribution visualisation.
- Downloadable prediction results.
- Input validation and error handling.
- Model caching for efficient performance.

## Model Performance

The underlying machine learning model was developed and evaluated during Week 2 of the internship.

| Metric | Score |
|---|---:|
| Accuracy | 89.58% |
| Precision | 88.76% |
| Recall | 90.64% |
| F1-score | 89.69% |

### Model Architecture

- Feature Extraction: TF-IDF
- N-gram Range: Unigrams and Bigrams
- Classifier: Logistic Regression
- Maximum Features: 10,000

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- Joblib
- Matplotlib

## Project Structure

```text
NeuroNLP/
│
├── app.py
├── sentiment_pipeline.joblib
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Overlord669/Skilzme-First-Sentiment-Classifier.git
```

### 2. Navigate to the project directory

```bash
cd Skilzme-First-Sentiment-Classifier
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Input Format

For batch analysis, upload a CSV file containing a column of movie reviews.

Example:

| review |
|---|
| This movie was fantastic and entertaining. |
| The storyline was boring and disappointing. |
| I really enjoyed watching this film. |

## Important Note

The model is a machine learning classifier and may occasionally misclassify reviews, particularly those involving sarcasm, complex expressions or subtle language.

Confidence scores represent the model's predicted probability, not a guarantee of correctness.

## Acknowledgements

Developed as part of a Machine Learning internship project at SkillMe.

**Project: NeuroNLP – Sentiment Analyzer**

Built with Python, Scikit-learn and Streamlit.
