import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import re

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import re

# Load trained ML model
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Load dataset
df = pd.read_csv("sentiment_reviews.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def predict_sentiment(review):
    cleaned = clean_text(review)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)[0]
    return prediction

# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Trustpilot Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("sentiment_reviews.csv")

df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)

# ==========================================
# Title
# ==========================================

st.title("Trustpilot Customer Review Sentiment Analysis")

st.write(
    "Interactive analysis of customer reviews collected "
    "from Trustpilot for eight companies."
)

# ==========================================
# Sidebar Filter
# ==========================================

st.sidebar.header("Filters")

companies = ["All Companies"] + sorted(
    df["Company"].dropna().unique().tolist()
)

selected_company = st.sidebar.selectbox(
    "Select Company",
    companies
)

# Apply filter
if selected_company == "All Companies":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["Company"] == selected_company
    ].copy()

# ==========================================
# KPI Calculations
# ==========================================

total_reviews = len(filtered_df)

average_rating = filtered_df["Rating"].mean()

positive_count = (
    filtered_df["Sentiment"] == "Positive"
).sum()

negative_count = (
    filtered_df["Sentiment"] == "Negative"
).sum()

neutral_count = (
    filtered_df["Sentiment"] == "Neutral"
).sum()

positive_percentage = (
    positive_count / total_reviews * 100
    if total_reviews > 0 else 0
)

negative_percentage = (
    negative_count / total_reviews * 100
    if total_reviews > 0 else 0
)

neutral_percentage = (
    neutral_count / total_reviews * 100
    if total_reviews > 0 else 0
)

# ==========================================
# KPI Cards
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Reviews",
        f"{total_reviews:,}"
    )

with col2:
    st.metric(
        "Average Rating",
        f"{average_rating:.2f} / 5"
    )

with col3:
    st.metric(
        "Positive Reviews",
        f"{positive_percentage:.2f}%"
    )

with col4:
    st.metric(
        "Negative Reviews",
        f"{negative_percentage:.2f}%"
    )

st.divider()

# ==========================================
# Charts Row 1
# ==========================================

col1, col2 = st.columns(2)

# ------------------------------------------
# Rating Distribution
# ------------------------------------------

with col1:

    st.subheader("Rating Distribution")

    rating_counts = (
        filtered_df["Rating"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    rating_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Customer Rating Distribution")

    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)

# ------------------------------------------
# Sentiment Distribution
# ------------------------------------------

with col2:

    st.subheader("Sentiment Distribution")

    sentiment_counts = (
        filtered_df["Sentiment"]
        .value_counts()
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sentiment_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    ax.set_title("Customer Sentiment")

    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)

# ==========================================
# Company Comparison
# ==========================================

st.subheader("Average Rating by Company")

company_rating = (
    df.groupby("Company")["Rating"]
    .mean()
    .sort_values()
)

fig, ax = plt.subplots(figsize=(10, 5))

company_rating.plot(
    kind="bar",
    ax=ax
)

ax.set_xlabel("Company")
ax.set_ylabel("Average Rating")
ax.set_title("Average Rating Comparison")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

# ==========================================
# Sentiment by Company
# ==========================================

st.subheader("Sentiment Distribution by Company")

company_sentiment = pd.crosstab(
    df["Company"],
    df["Sentiment"]
)

fig, ax = plt.subplots(figsize=(12, 6))

company_sentiment.plot(
    kind="bar",
    ax=ax
)

ax.set_xlabel("Company")
ax.set_ylabel("Number of Reviews")
ax.set_title("Sentiment by Company")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

# ==========================================
# Company Summary Table
# ==========================================

st.subheader("Company Analysis Summary")

summary = df.groupby("Company").agg(
    Total_Reviews=("Company", "count"),
    Average_Rating=("Rating", "mean")
).reset_index()

summary["Average_Rating"] = (
    summary["Average_Rating"].round(2)
)

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True
)

# ==========================================
# Footer
# ==========================================

st.divider()

st.caption(
    "Trustpilot Customer Review Sentiment Analysis | "
    "Python, Selenium, Pandas, Matplotlib & Streamlit"
)
st.divider()

st.subheader("🤖 Customer Review Sentiment Predictor")

user_review = st.text_area(
    "Enter a customer review:",
    placeholder="Example: The service was excellent and I really enjoyed it."
)

if st.button("Predict Sentiment"):

    if user_review.strip():

        prediction = predict_sentiment(user_review)

        st.success(
            f"Predicted Sentiment: {prediction}"
        )

    else:

        st.warning("Please enter a review first.")
        st.divider()

st.subheader("📊 Machine Learning Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "90.68%")
col2.metric("Negative F1", "95.24%")
col3.metric("Positive F1", "79.01%")
col4.metric("Neutral F1", "13.33%")
st.subheader("📈 Overall Sentiment Distribution")

sentiment_counts = df["Sentiment"].value_counts()

st.bar_chart(sentiment_counts)
st.subheader("🏢 Sentiment by Company")

company_sentiment = pd.crosstab(
    df["Company"],
    df["Sentiment"]
)

st.bar_chart(company_sentiment)