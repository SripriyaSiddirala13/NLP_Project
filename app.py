
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Create FastAPI application
app = FastAPI(title="Sentiment_Aware_Product_Recommender")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Download stopwords
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Load trained ML model
model = joblib.load("sentiment_pipeline.joblib")

# Load product recommendations
recommendations = pd.read_csv("product_recommendations.csv")


# Input data format
class ReviewData(BaseModel):
    review_text: str


# NLP preprocessing
def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"[^a-z\s]", " ", text)

    words = [
        stemmer.stem(word)
        for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)


# Prediction API
@app.post("/predict")
def predict(data: ReviewData):

    cleaned_review = clean_text(data.review_text)

    prediction = int(model.predict([cleaned_review])[0])

    probability = model.predict_proba([cleaned_review])[0]

    positive_probability = float(probability[1])

    sentiment = (
        "Positive Review"
        if prediction == 1
        else "Negative Review"
    )

    return {
        "prediction": prediction,
        "sentiment": sentiment,
        "positive_probability": round(positive_probability, 4)
    }


# Product Recommendation API
@app.get("/recommend")
def recommend():

    top_products = recommendations.sort_values(
        by=["Adjusted_Rating", "Total_Reviews"],
        ascending=[False, False]
    ).head(10)

    return {
        "recommendations": top_products.to_dict(orient="records")
    }


# Home API
@app.get("/")
def home():

    return {
        "message": "Sentiment-Aware Product Recommender API is running"
    }
