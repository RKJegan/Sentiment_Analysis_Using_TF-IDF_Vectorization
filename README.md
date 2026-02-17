🧠 Sentiment Analysis using Machine Learning

This project builds a Sentiment Analysis Model using Natural Language Processing (NLP) and Machine Learning to classify text reviews as positive or negative or neutral.

The model uses TF-IDF Vectorization and Logistic Regression for classification.

📌 Project Overview

The goal of this project is to:

Preprocess raw text data

Convert text into numerical features using TF-IDF

Train a Logistic Regression model

Evaluate model performance

Predict sentiment from user input in real-time

🛠️ Technologies Used

Python

Pandas

NumPy

NLTK

Scikit-learn

📂 Dataset

The dataset must contain:

review → Text data

sentiment → Target label (e.g., positive / negative (/neutral if needed)


⚙️ Installation

Install required libraries:

pip install pandas numpy nltk scikit-learn

🚀 How to Run

Place your dataset as data.csv in the project folder.

Run the Python script:

python sentiment_analysis.py


Enter a review when prompted.

Type exit to stop the program.

🔍 Project Workflow
1️⃣ Import Libraries

Libraries like Pandas, NLTK, and Scikit-learn are used.

2️⃣ Load Dataset

The dataset is loaded using Pandas.

3️⃣ Text Preprocessing

Convert to lowercase

Remove punctuation

Remove numbers

Remove stopwords

Clean the review text

4️⃣ Train-Test Split

Data is split into 80% training and 20% testing.

5️⃣ Feature Extraction

TF-IDF vectorization converts text into numerical format.

6️⃣ Model Training

Logistic Regression model is trained on training data.

7️⃣ Model Evaluation

Accuracy Score

Classification Report

Confusion Matrix

8️⃣ User Input Prediction

The model predicts sentiment for custom user input.

📊 Model Evaluation Metrics

Accuracy

Precision

Recall

F1-Score

Confusion Matrix


👨‍💻 Author

Jegan R K 
