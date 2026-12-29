# 🎬 NeuroNLP: Intelligent Sentiment Analyzer

**An end-to-end Natural Language Processing and Machine Learning project for analysing movie reviews and classifying opinions as Positive or Negative.**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![NLP](https://img.shields.io/badge/Field-NLP-green)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-red)

## 1. Project Overview

NeuroNLP is a movie review sentiment analysis project developed as part of a Machine Learning internship at SkillMe.

The project explores how machine learning and Natural Language Processing can be used to identify the sentiment expressed in written reviews.

It follows a three-week development journey, progressing from building an initial sentiment classification model to improving its performance and transforming it into an interactive web application.

The final application allows users to analyse individual movie reviews or upload CSV files containing multiple reviews for batch sentiment classification.
### 🚀 Live Demo

Try NeuroNLP here: [NeuroNLP Sentiment Analyzer](https://neuronlp-sentiment-analyzer.streamlit.app/)

## 2. Project Development Journey

### Week 1: Building the Initial Sentiment Classifier

The first phase focused on developing a basic machine learning model capable of classifying movie reviews as positive or negative.

**Dataset:**
- IMDB Movie Reviews Dataset.
- 50,000 movie reviews.
- 25,000 positive reviews.
- 25,000 negative reviews.

**Implementation:**
- Text preprocessing and cleaning.
- Removal of HTML tags and punctuation.
- Lowercase text conversion.
- Feature extraction using CountVectorizer.
- Model training using Logistic Regression.
- Training and testing using an 80:20 split.

**Model Performance:**

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 87.71% |

This initial model established the foundation for subsequent improvements.

### Week 2: Better Features and Honest Evaluation

The second phase focused on improving the initial model through better feature extraction and more comprehensive evaluation.

**Key Improvements:**
- Replaced CountVectorizer with TF-IDF.
- Introduced unigram and bigram feature extraction.
- Used Logistic Regression for classification.
- Evaluated the model using multiple performance metrics.
- Examined influential positive and negative words.
- Investigated model limitations and prediction behaviour.
- Built and saved a reusable machine learning pipeline.

**Final Model Configuration:**
- Feature Extraction: TF-IDF.
- N-gram Range: (1, 2).
- Maximum Features: 10,000.
- Classifier: Logistic Regression.
- Maximum Iterations: 1,000.

**Model Performance:**

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 89.58% |
| Precision | 88.76% |
| Recall | 90.64% |
| F1-score | 89.69% |

The improved model achieved an accuracy increase of 1.87 percentage points compared with the Week 1 model.

**Model Evaluation and Interpretation**

The model was evaluated using:
- Confusion matrix.
- Classification report.
- Precision, recall and F1-score.
- Feature coefficient analysis.
- Custom review predictions.

One interesting observation was that the model sometimes struggled with expressions such as "Not bad at all."

This demonstrated that high classification accuracy does not eliminate every prediction error, particularly when dealing with contextual language and complex expressions.

**Model Saving and Reusability**

The trained pipeline was saved using Joblib:

`sentiment_pipeline.joblib`

This allowed the trained model to be reused in the Week 3 application without retraining.

### Week 3: NeuroNLP Sentiment Analyzer Web Application

The third phase transformed the trained machine learning pipeline into an interactive web application using Streamlit.

The goal was to make the sentiment classifier accessible through a simple interface.

**Application Features**

1. Single Review Analysis
   - Users can enter individual movie reviews.
   - The application predicts Positive or Negative sentiment.
   - Displays prediction confidence scores.
   - Provides visually distinct sentiment results.

2. Batch CSV Analysis
   - Users can upload CSV files containing multiple reviews.
   - Select the column containing review text.
   - Analyse multiple reviews simultaneously.
   - Display predictions and confidence scores for individual reviews.

3. Data Visualisation
   - Displays the total number of reviews analysed.
   - Summarises positive and negative predictions.
   - Generates a sentiment distribution bar chart.

4. Downloadable Results
   - Users can download analysed reviews and their predictions as a CSV file.

5. Input Validation and Error Handling
   - Detects empty text submissions.
   - Rejects reviews containing fewer than three words in single-review mode.
   - Handles empty CSV files.
   - Handles blank review entries.
   - Restricts file uploads to CSV format.
   - Provides user-friendly error and warning messages.

6. Model Efficiency
   - Uses Streamlit's `st.cache_resource` to load the trained model once and reuse it during the application session.

## 3. Technologies and Tools

The project was developed using:

| Technology | Application |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and processing |
| Scikit-learn | Machine learning and model evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Matplotlib | Data visualisation |
| Google Colab | Development environment |
| GitHub | Version control and project documentation |

## 4. Project Structure

```text
Skilzme-First-Sentiment-Classifier/
│
├── app.py
│   └── Streamlit sentiment analysis application
│
├── sentiment_pipeline.joblib
│   └── Trained TF-IDF and Logistic Regression pipeline
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
└── Skilzme_First_Sentiment_Classifier.ipynb
    └── Machine learning development and experimentation
```

## 5. Installation and Usage

Follow these instructions to run NeuroNLP locally.

### Prerequisites

- Python 3.9 or later.
- Git.
- A code editor such as VS Code.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Overlord669/Skilzme-First-Sentiment-Classifier.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Skilzme-First-Sentiment-Classifier
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 6. Sample Input

For batch analysis, upload a CSV file containing a column of movie reviews.

Example:

| review |
|---|
| This movie was absolutely fantastic and entertaining. |
| The storyline was boring and disappointing. |
| I really enjoyed watching this wonderful film. |

The application will generate sentiment predictions and confidence scores for the reviews.

## 7. Limitations and Future Improvements

Although NeuroNLP provides useful sentiment classification capabilities, some limitations remain.

**Current Limitations:**
- The model can misclassify reviews containing sarcasm or complex expressions.
- Predictions are limited to Positive and Negative categories.
- Confidence scores represent model probabilities and are not guarantees of correctness.
- ## 8. Application Screenshots

### Home Interface
![NeuroNLP Home Interface](4.%20screenshots/home-interface.png)

### Single Review Analysis
![Single Review Analysis](4.%20screenshots/single-review-analysis.png)

### Batch CSV Analysis
![Batch CSV Analysis](4.%20screenshots/batch-csv-analysis.png)

**Potential Future Improvements:**
- Introduce a three-class sentiment classification system: Positive, Negative and Neutral.
- Experiment with advanced NLP models such as BERT.
- Improve contextual understanding and handling of negation.
- Add more interactive visualisations.
- Deploy the application on a permanent public hosting platform.

## 9. Key Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing.
- Text preprocessing and feature extraction.
- Machine learning model development.
- Model evaluation and performance interpretation.
- TF-IDF and n-gram feature engineering.
- Building reusable machine learning pipelines.
- Model serialization and deployment preparation.
- Developing interactive applications with Streamlit.
- Batch data processing and visualisation.
- Input validation and error handling.
- GitHub project management and documentation.

  ## Week 4: Transformer Model Comparison

In Week 4, I extended the NeuroNLP Sentiment Studio by comparing my custom TF-IDF + Logistic Regression model with a pre-trained DistilBERT transformer from Hugging Face.

Both models were evaluated on the same 300 IMDB movie reviews.

### Model Comparison Results

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 92.00% | 91.33% |
| Total Prediction Time | 0.4547 s | 298.4438 s |
| Average Time per Review | 0.001516 s | 0.994813 s |

### Key Findings

The TF-IDF + Logistic Regression model achieved slightly higher accuracy and was considerably faster in this evaluation.

This experiment demonstrates that traditional machine learning models can deliver competitive sentiment classification performance while requiring significantly less computational time than transformer-based models in certain environments.

### New Features

- Integrated a pre-trained DistilBERT sentiment analysis model.
- Added a Compare Models mode to the Streamlit application.
- Implemented side-by-side model predictions.
- Used model caching to improve application efficiency.
- Added text truncation for transformer input handling.

  ### Model Comparison Screenshot

![Week 4 Model Comparison](week4_model_comparison.png)

## 10. Acknowledgements

This project was developed as part of my Machine Learning internship at **SkillMe**.

I appreciate the opportunity to learn, experiment, build and improve my practical understanding of machine learning and Natural Language Processing.

---

**Project Name:** NeuroNLP: Sentiment Analyzer  
**Developer:** Ikenna Basil Nwonu  
**Internship:** Machine Learning Internship, SkillMe  
**GitHub:** [Overlord669](https://github.com/Overlord669)

*Building, learning and improving through practical machine learning.*
