
# AI-Powered Sentiment Analysis System

## 1. Project Overview

The AI-Powered Sentiment Analysis System is a machine learning project that analyzes customer reviews and classifies their sentiment into three categories: Positive, Negative, and Neutral.

The project uses Natural Language Processing (NLP) techniques to preprocess review text, convert text into numerical features using TF-IDF, and train machine learning models for sentiment classification.

A Streamlit web application allows users to enter a review and view its predicted sentiment.

## 2. Objectives

- Understand and preprocess customer review data.
- Perform exploratory data analysis (EDA).
- Convert text into numerical features using TF-IDF.
- Train and compare Naive Bayes and Logistic Regression classifiers.
- Evaluate models using classification metrics and a confusion matrix.
- Apply cross-validation and Grid Search for model selection and hyperparameter tuning.
- Save the selected machine learning pipeline.
- Build a simple interactive sentiment analysis application using Streamlit.

## 3. Dataset

The project uses the provided customer review dataset, originally containing 10,000 records.

The dataset includes review text, sentiment labels, and supporting information such as category and source.

- **Input feature:** Review text
- **Target variable:** Sentiment
- **Sentiment classes:** Positive, Negative, Neutral
- **Data format:** CSV

Duplicate review text was removed before model training to reduce the risk of identical reviews appearing in both the training and testing sets. The resulting dataset contains approximately 300 unique reviews.

## 4. Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Logistic Regression
- Joblib
- Streamlit
- Jupyter Notebook

## 5. Project Workflow

1. Load and inspect the dataset.
2. Check for missing values and duplicate reviews.
3. Explore sentiment distributions and review characteristics.
4. Preprocess text by converting it to lowercase and removing HTML tags, URLs, unwanted characters, and extra spaces.
5. Extract text features using TF-IDF.
6. Split the data into training and testing sets.
7. Train Naive Bayes and Logistic Regression pipelines.
8. Compare model performance using evaluation metrics.
9. Perform cross-validation and Grid Search.
10. Select and save the final trained pipeline.
11. Load the saved model in the Streamlit application.
12. Predict sentiment for user-entered reviews.

## 6. Model Evaluation

The project compares two supervised machine learning models:

- Multinomial Naive Bayes
- Logistic Regression

The models are evaluated using accuracy, precision, recall, F1-score, and confusion matrices. Cross-validation and Grid Search are used during model selection and tuning.

The reported test accuracy for both models was 100% on the current held-out test set. This result applies to the evaluated test data and does not guarantee the same performance on new, real-world reviews.

Detailed metrics, model comparison, and experimental results will be documented in the evaluation report.

## 7. Project Structure

```text
AI-Powered Sentiment Analysis System/
├── data/
│   └── month_2_sentiment_analysis_dataset_10000.csv
├── notebooks/
│   └── sentiment_analysis.ipynb
├── models/
│   └── sentiment_model.pkl
├── app.py
├── requirements.txt
└── README.md
```

The filenames shown above should match the actual files in the repository.

## 8. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/epuriakshita7-hue/AI-Powered-Sentiment-Analysis.git
cd AI-Powered-Sentiment-Analysis
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to use the application.

Ensure that the trained model exists at `models/sentiment_model.pkl` before starting the application.

## 9. Using the Application

1. Open the Streamlit application.
2. Enter a customer review in the text box.
3. Click **Analyze Sentiment**.
4. View the predicted sentiment.
5. View the model's estimated class probabilities, where available.

## 10. Limitations

- Removing duplicate reviews reduces the dataset from 10,000 records to approximately 300 unique reviews.
- The limited variety of unique reviews may affect generalization to new customer feedback.
- TF-IDF represents text using weighted word features and does not fully understand context or meaning.
- Short or unfamiliar expressions may be misclassified.
- High test accuracy on this dataset should not be interpreted as guaranteed real-world accuracy.

## 11. Future Improvements

- Evaluate the model on a larger and more diverse collection of independently written reviews.
- Add more representative examples for all three sentiment classes.
- Test the application with varied real-world customer feedback.
- Improve the application interface and include illustrative screenshots.

## 12. Conclusion

This project demonstrates an end-to-end NLP and machine learning workflow for classifying customer reviews. It covers data exploration, text preprocessing, TF-IDF feature extraction, supervised model training, evaluation, cross-validation, hyperparameter tuning, model serialization, and deployment through a Streamlit application.