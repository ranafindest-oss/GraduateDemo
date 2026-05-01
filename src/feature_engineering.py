import numpy as np
import pandas as pd

SENTIMENT_MAP = {"negative": -1, "neutral": 0, "positive": 1}
TRAFFIC_MAP = {"low": 0, "medium": 1, "high": 2}
STAGE_MAP = {"Seed": 0.2, "Series A": 0.5, "Series B": 0.8, "Series C+": 1.1}

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create model-friendly features from raw company data.

    This function handles missing values and transforms raw business signals
    into numerical features that a machine learning model can use.
    """
    # Work on a copy to avoid modifying original data
    df = df.copy()

    # -----------------------------
    # 1. Handle missing values (numeric)
    # -----------------------------
    # Use median because it's robust to outliers
    numeric_defaults = {
        "revenue_millions": df["revenue_millions"].median(),
        "web_visits_k": df["web_visits_k"].median(),
        "hiring_growth_percent": df["hiring_growth_percent"].median(),
        "product_usage_score": df["product_usage_score"].median(),
        "free_trial_accounts": df["free_trial_accounts"].median(),
        "number_of_employees": df["number_of_employees"].median(),
    }

    # Fill missing numeric values with median
    for column, value in numeric_defaults.items():
        df[column] = df[column].fillna(value)

    # -----------------------------
    # 2. Handle missing values (categorical)
    # -----------------------------
    # Use the most frequent value (mode)
    df["news_sentiment"] = df["news_sentiment"].fillna(df["news_sentiment"].mode()[0])
    df["web_traffic_level"] = df["web_traffic_level"].fillna(df["web_traffic_level"].mode()[0])
    df["funding_stage"] = df["funding_stage"].fillna(df["funding_stage"].mode()[0])

    # -----------------------------
    # 3. Feature transformations
    # -----------------------------
    # Log transform to reduce skewness in large-scale features
    df["log_revenue"] = np.log1p(df["revenue_millions"])
    df["log_web_visits"] = np.log1p(df["web_visits_k"])

    # Convert categorical text into numeric scores
    df["sentiment_score"] = df["news_sentiment"].map(SENTIMENT_MAP)
    df["traffic_score"] = df["web_traffic_level"].map(TRAFFIC_MAP)

    # Normalize growth percentage to smaller scale
    df["growth_score"] = df["hiring_growth_percent"] / 10.0

    # Convert funding stage into a numerical maturity score
    df["stage_score"] = df["funding_stage"].map(STAGE_MAP)

    # -----------------------------
    # 4. Combine features into an intent signal
    # -----------------------------
    # Weighted combination of signals representing company interest/quality
    df["intent_score"] = (
        0.35 * df["growth_score"]
        + 0.25 * df["sentiment_score"]
        + 0.25 * df["traffic_score"]
        + 0.25 * df["stage_score"]
        + 0.15 * (df["product_usage_score"] / 100.0)
        + 0.10 * np.log1p(df["free_trial_accounts"])
    )

    # -----------------------------
    # 5. Create a latent engagement score
    # -----------------------------
    # Combine business + behavioral signals into a single latent score
    latent = (
        0.55 * df["log_revenue"]
        + 0.30 * np.log1p(df["number_of_employees"])
        + 0.85 * df["intent_score"]
        + 0.35 * df["log_web_visits"]
        + 0.20 * (df["product_usage_score"] / 100.0)
    )

    # -----------------------------
    # 6. Convert to probability
    # -----------------------------
    # Sigmoid function converts score into probability (0 to 1)
    p = 1 / (1 + np.exp(-(latent - latent.mean())))

    # -----------------------------
    # 7. Create final label (Engage / Don't Engage)
    # -----------------------------
    # Top 40% of companies (by probability) are labeled as Engage
    df["engage"] = (p > np.quantile(p, 0.60)).astype(int)

    return df