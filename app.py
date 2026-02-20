import streamlit as st
import pickle
import numpy as np
import os

# Get absolute paths based on script location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load models with absolute paths
roi_model = pickle.load(open(os.path.join(MODEL_DIR, "roi_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb"))
kmeans = pickle.load(open(os.path.join(MODEL_DIR, "kmeans.pkl"), "rb"))

st.title("🎬 CineAI — Film Success Intelligence Platform")

st.markdown("Enter film details to predict financial and distribution strategy.")

# User Inputs
budget = st.number_input("Budget (in dollars)", min_value=100000)
popularity = st.number_input("Expected Popularity Score", min_value=0.0)
runtime = st.number_input("Runtime (minutes)", min_value=60)
vote_average = st.slider("TMDB Vote Average", 0.0, 10.0, 7.0)
imdb_rating = st.slider("IMDb Rating", 0.0, 10.0, 7.0)
meta_score = st.slider("Meta Score", 0, 100, 70)
release_year = st.number_input("Release Year", min_value=1980, max_value=2035)

# Compute rating index
rating_index = (
    vote_average * 0.4 +
    imdb_rating * 0.4 +
    (meta_score / 10) * 0.2
)

if st.button("Analyze Film Strategy"):

    # Prepare input for ROI model
    features = np.array([[
        budget,
        popularity,
        runtime,
        vote_average,
        imdb_rating,
        meta_score,
        release_year,
        rating_index
    ]])

    # Predict log ROI
    log_roi_pred = roi_model.predict(features)
    roi_pred = np.expm1(log_roi_pred)[0]
    
    # Business realism correction layer
    roi_raw = roi_pred  # Store original prediction
    
    if imdb_rating < 5:
        roi_pred *= 0.75  # Poor ratings hurt profitability
    
    if meta_score < 40:
        roi_pred *= 0.85  # Critical failure reduces ROI
    
    if popularity < 20:
        roi_pred *= 0.8  # Low buzz means weak box office
    
    # Cap extreme ROI predictions (realistic ceiling)
    roi_pred = min(roi_pred, 10)

    st.subheader("📈 Financial Prediction")
    st.write(f"Predicted ROI: **{roi_pred:.2f}x**")
    
    # Show adjustment if significant
    if abs(roi_raw - roi_pred) > 0.5:
        st.caption(f"(Adjusted from {roi_raw:.2f}x based on market realism)")

    # Determine success level
    if roi_pred >= 2.5:
        success = "High Success"
    elif roi_pred >= 1:
        success = "Moderate Success"
    else:
        success = "Low Success"

    st.write(f"Success Category: **{success}**")

    # Clustering for strategy
    cluster_features = np.array([[
        budget,
        popularity,
        rating_index,
        runtime,
        roi_pred
    ]])

    scaled = scaler.transform(cluster_features)
    cluster = kmeans.predict(scaled)[0]

    # Smarter platform strategy logic based on real producer decisions
    if budget >= 150_000_000 and popularity >= 100:
        strategy = "🌍 Theatrical Global Release"
        strategy_desc = "Massive budget and buzz warrant wide theatrical push"
    
    elif budget <= 15_000_000 and roi_pred >= 3:
        strategy = "🎥 Streaming + Festival Strategy"
        strategy_desc = "Low budget, high ROI potential - perfect for streaming plus awards circuit"
    
    elif roi_pred < 1.2:
        strategy = "📺 Direct-to-Streaming Release"
        strategy_desc = "Weak profitability forecast - avoid theatrical costs"
    
    elif popularity < 30 and budget > 40_000_000:
        strategy = "⚠️ Limited Theatrical + Fast OTT Release"
        strategy_desc = "Risky mid-budget with weak buzz - minimize losses"
    
    else:
        strategy = "🎬 Hybrid Release (Theatre + OTT)"
        strategy_desc = "Balanced approach maximizes reach and revenue"

    st.subheader("🎯 Strategic Recommendation")
    st.write(f"Market Segment: **Cluster {cluster}**")
    st.write(f"Recommended Distribution: **{strategy}**")
    st.write(f"Rationale: {strategy_desc}")

