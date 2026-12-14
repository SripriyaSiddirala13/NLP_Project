
import streamlit as st
import requests
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Sentiment-Aware Product Recommender",
    page_icon="🛍️",
    layout="centered"
)

# Application title
st.title("🛍️ Sentiment-Aware Product Recommender")

st.write(
    "Analyze customer reviews and discover products "
    "based on customer sentiment."
)

# Review input
st.subheader("Customer Review Analysis")

review_text = st.text_area(
    "Enter your product review",
    placeholder="Example: This product is amazing and has excellent quality..."
)

# Sentiment prediction
if st.button("Analyze Sentiment"):

    if review_text.strip() == "":
        st.warning("Please enter a review.")

    else:

        input_data = {
            "review_text": review_text
        }

        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json=input_data
            )

            if response.status_code == 200:

                result = response.json()

                st.subheader("Sentiment Analysis Result")

                if result["prediction"] == 1:
                    st.success(result["sentiment"])
                else:
                    st.warning(result["sentiment"])

                st.write(
                    "Positive Sentiment Probability:",
                    round(
                        result["positive_probability"] * 100,
                        2
                    ),
                    "%"
                )

            else:
                st.error("Unable to analyze the review.")

        except requests.exceptions.ConnectionError:
            st.error("FastAPI server is not running.")


# Product recommendations
st.divider()

st.subheader("⭐ Product Recommendations")

if st.button("Get Top 10 Recommendations"):

    try:
        response = requests.get(
            "http://127.0.0.1:8000/recommend"
        )

        if response.status_code == 200:

            result = response.json()

            recommendations = pd.DataFrame(
                result["recommendations"]
            )

            st.success("Top recommended products")

            st.dataframe(
                recommendations,
                use_container_width=True
            )

        else:
            st.error("Unable to fetch recommendations.")

    except requests.exceptions.ConnectionError:
        st.error("FastAPI server is not running.")


# Footer
st.divider()

st.caption(
    "Powered by NLP, TF-IDF and Logistic Regression"
)
