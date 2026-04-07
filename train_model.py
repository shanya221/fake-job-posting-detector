# =========================================
# FAKE JOB DETECTION - PHASE 1
# Data Cleaning → Preprocessing → Training
# =========================================

import pandas as pd
import numpy as np
import re
import string
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from scipy.sparse import hstack


# =========================================
# 1. LOAD DATASET
# =========================================

print("Loading dataset...")

df = pd.read_csv("fake_job_postings.csv")

print("Dataset Loaded Successfully!")
print("Shape of dataset:", df.shape)
print(df.head())


# =========================================
# 2. HANDLE MISSING VALUES
# =========================================

print("\nHandling missing values...")

# Fill text columns with empty string
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

for col in text_columns:
    df[col] = df[col].fillna("")

# Fill categorical columns with 'Unknown'
categorical_columns = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")

# Binary columns
binary_columns = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]

for col in binary_columns:
    df[col] = df[col].fillna(0)

print("Missing values handled!")


# =========================================
# 3. CREATE A COMBINED TEXT COLUMN
# =========================================

print("\nCombining text columns...")

df["combined_text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

print("Text columns combined!")


# =========================================
# 4. TEXT CLEANING FUNCTION
# =========================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


print("\nCleaning text data...")
df["combined_text"] = df["combined_text"].apply(clean_text)
print("Text cleaned!")


# =========================================
# 5. DEFINE FEATURES (X) AND TARGET (y)
# =========================================

X_text = df["combined_text"]

# Numeric features
X_numeric = df[[
    "telecommuting",
    "has_company_logo",
    "has_questions"
]]

y = df["fraudulent"]


# =========================================
# 6. CONVERT TEXT TO NUMBERS (TF-IDF)
# =========================================

print("\nApplying TF-IDF Vectorization...")

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_text_tfidf = tfidf.fit_transform(X_text)

print("TF-IDF applied!")


# =========================================
# 7. COMBINE TEXT + NUMERIC FEATURES
# =========================================

print("\nCombining text and numeric features...")

X_final = hstack([X_text_tfidf, X_numeric])

print("Features combined!")


# =========================================
# 8. TRAIN-TEST SPLIT
# =========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X_final,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   # Important for imbalanced dataset
)

print("Data split completed!")


# =========================================
# 9. TRAIN MODEL (Logistic Regression)
# =========================================

print("\nTraining model...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

model.fit(X_train, y_train)

print("Model trained successfully!")


# =========================================
# 10. EVALUATE MODEL
# =========================================

print("\nEvaluating model...")

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))



# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

conf_matrix = confusion_matrix(y_test, y_pred).tolist()

metrics = {
    "accuracy": round(float(accuracy), 4),
    "precision": round(float(precision), 4),
    "recall": round(float(recall), 4),
    "f1_score": round(float(f1), 4),
    "confusion_matrix": conf_matrix
}

# Save metrics
with open("metrics.json", "w") as f:
    json.dump(metrics, f)

print("\nEvaluation metrics saved to metrics.json")
# =========================================
# 11. SAVE MODEL & VECTORIZER
# =========================================

print("\nSaving model and vectorizer...")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))

print("Model and Vectorizer saved successfully!")


print("\nPHASE 1 COMPLETED SUCCESSFULLY 🚀")