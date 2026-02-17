# Importing Libraries

import pandas as pd
import numpy as np
import re
import string
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')


# Load Dataset

df = pd.read_csv("data.csv")   # change path if needed

print("Dataset Shape:", df.shape)
print(df.head())


# Check Class Distribution

print("\nSentiment Distribution:")
print(df['sentiment'].value_counts())


# Text Preprocessing

stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    text = re.sub(r'\d+', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['cleaned_review'] = df['review'].apply(preprocess_text)

# Dropping null values from dataset
df = df.dropna(subset =['review','sentiment'])
df = df.reset_index(drop=True)


# Train-Test Split

X = df['cleaned_review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# TF-IDF Vectorization

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)


# Logistic Regression Model

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)


# Predictions

y_pred = model.predict(X_test_tfidf)


# Accuracy, Classification Report, Confusion Matrix

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# user input prediction

while True:
    user_ip = input("\nEnter a analysis statement (or type 'exit' to stop)  : ")

    if user_ip.lower() == "exit" :
        break

    clean_ip = preprocess_text(user_ip)
    ip_tfidf = tfidf.transform([clean_ip])

    prediction = model.predict(ip_tfidf)

    print("Predicted Sentiment : ",prediction[0])