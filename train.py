
import pandas as pd
import re
import nltk
import joblib
import warnings

warnings.filterwarnings("ignore")

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("TRAINING STARTED")

# Download stopwords
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Load dataset
df = pd.read_csv("Reviews.csv")

print("Dataset Shape:", df.shape)
print(df.head())
print(df.info())

print("\nMissing Values:")
print(df[["Text", "Score", "ProductId"]].isnull().sum())

print("\nDuplicates:", df.duplicated().sum())

# Remove missing values and duplicates
df = df.dropna(subset=["Text", "Score", "ProductId"])
df = df.drop_duplicates()

# Use a sample for faster training
if len(df) > 50000:
    df = df.sample(n=50000, random_state=42)

# Convert Score to numeric
df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
df = df.dropna(subset=["Score"])

# Remove neutral reviews
df = df[df["Score"] != 3]

# Create sentiment labels
# 0 = Negative, 1 = Positive
df["Sentiment"] = df["Score"].apply(
    lambda score: 0 if score <= 2 else 1
)

# NLP preprocessing
df["Clean_Text"] = df["Text"].astype(str).str.lower()

df["Clean_Text"] = df["Clean_Text"].str.replace(
    r"http\S+|www\S+", "", regex=True
)

df["Clean_Text"] = df["Clean_Text"].str.replace(
    r"[^a-z\s]", " ", regex=True
)

df["Clean_Text"] = df["Clean_Text"].apply(
    lambda text: " ".join(
        [stemmer.stem(word)
         for word in text.split()
         if word not in stop_words]
    )
)

# Remove empty reviews
df = df[df["Clean_Text"].str.strip() != ""]

print("\nProcessed Dataset Shape:", df.shape)
print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

# Separate features and target
x = df["Clean_Text"]
y = df["Sentiment"]

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF and Logistic Regression Pipeline
LR_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 1),
        sublinear_tf=True
    )),

    ("classifier", LogisticRegression(
        max_iter=300,
        class_weight="balanced",
        solver="liblinear"
    ))
])

# Train model
print("\nTraining model...")

LR_pipeline.fit(x_train, y_train)

# Predictions
y_pred = LR_pipeline.predict(x_test)

# Evaluation
acc = accuracy_score(y_test, y_pred)

print("\nAccuracy:", acc * 100)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Predict sentiment probabilities
print("\nGenerating Product Recommendations...")

probabilities = LR_pipeline.predict_proba(df["Clean_Text"])

# Positive sentiment probability
df["Positive_Probability"] = probabilities[:, 1]

# Convert probability into a rating between 1 and 5
df["Sentiment_Rating"] = (
    1 + 4 * df["Positive_Probability"]
)

# Calculate adjusted rating
df["Adjusted_Rating"] = (
    0.7 * df["Score"] +
    0.3 * df["Sentiment_Rating"]
)

# Product recommendations
product_recommendations = df.groupby("ProductId").agg(
    Average_Rating=("Score", "mean"),
    Average_Sentiment=("Positive_Probability", "mean"),
    Adjusted_Rating=("Adjusted_Rating", "mean"),
    Total_Reviews=("Score", "count")
).reset_index()

# Sort products by adjusted rating
product_recommendations = product_recommendations.sort_values(
    by=["Adjusted_Rating", "Total_Reviews"],
    ascending=[False, False]
)

# Save recommendations
product_recommendations.to_csv(
    "product_recommendations.csv",
    index=False
)

print("\nTop 10 Recommended Products:")
print(product_recommendations.head(10))

# Save processed reviews
df.to_csv("processed_reviews.csv", index=False)

# Save model using Joblib
joblib.dump(
    LR_pipeline,
    "sentiment_pipeline.joblib"
)

print("\nSaved: sentiment_pipeline.joblib")
print("Saved: product_recommendations.csv")
print("Saved: processed_reviews.csv")

print("\nTRAINING COMPLETED")
