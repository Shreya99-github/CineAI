from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Get absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load models
roi_model = pickle.load(open(os.path.join(MODEL_DIR, "roi_model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb"))
kmeans = pickle.load(open(os.path.join(MODEL_DIR, "kmeans.pkl"), "rb"))

@app.route('/')
def index():
    return render_template('index_new.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Extract inputs
        budget = float(data['budget'])
        popularity = float(data['popularity'])
        runtime = float(data['runtime'])
        vote_average = float(data['vote_average'])
        imdb_rating = float(data['imdb_rating'])
        meta_score = float(data['meta_score'])
        release_year = float(data['release_year'])
        
        # Compute rating index
        rating_index = (vote_average * 0.4 + imdb_rating * 0.4 + (meta_score / 10) * 0.2)
        
        # Prepare features for ROI prediction
        features = np.array([[
            budget, popularity, runtime, vote_average,
            imdb_rating, meta_score, release_year, rating_index
        ]])
        
        # Predict ROI with confidence bands
        log_roi_pred = roi_model.predict(features)
        roi_pred = np.expm1(log_roi_pred)[0]
        roi_raw = roi_pred
        
        # Calculate ROI confidence range using Random Forest estimators
        predictions = [tree.predict(features)[0] for tree in roi_model.estimators_]
        roi_low = np.expm1(np.percentile(predictions, 20))
        roi_high = np.expm1(np.percentile(predictions, 80))
        
        # Business realism correction
        if imdb_rating < 5:
            roi_pred *= 0.75
            roi_low *= 0.75
            roi_high *= 0.75
        if meta_score < 40:
            roi_pred *= 0.85
            roi_low *= 0.85
            roi_high *= 0.85
        if popularity < 20:
            roi_pred *= 0.8
            roi_low *= 0.8
            roi_high *= 0.8
        
        # Cap extreme ROI
        roi_pred = min(roi_pred, 10)
        roi_low = min(roi_low, 10)
        roi_high = min(roi_high, 10)
        
        # --- Scenario Forecasts (Studio-Style Modeling) ---
        conservative_roi = roi_low * 0.8
        expected_roi = roi_pred
        optimistic_roi = roi_high * 1.1
        
        # Scenario revenues
        conservative_revenue = conservative_roi * budget
        expected_revenue = expected_roi * budget
        optimistic_revenue = optimistic_roi * budget
        
        # Calculate financial metrics (using expected case)
        predicted_revenue = expected_roi * budget
        break_even = budget
        profit = predicted_revenue - budget
        
        # Revenue confidence range
        revenue_low = roi_low * budget
        revenue_high = roi_high * budget
        
        # --- Real Risk Score Assessment ---
        risk_score = 50  # base
        
        # Penalize weak ratings heavily
        if imdb_rating < 5:
            risk_score += 20
        if imdb_rating < 4:
            risk_score += 15
        
        if meta_score < 40:
            risk_score += 15
        
        if popularity < 30:
            risk_score += 10
        
        if budget > 100_000_000 and popularity < 60:
            risk_score += 15
        
        risk_score = min(risk_score, 100)
        
        # Determine risk level from score
        if risk_score >= 75:
            risk_level = "🔴 High Risk"
            risk_color = "#ef4444"
        elif risk_score >= 55:
            risk_level = "🟠 Moderate Risk"
            risk_color = "#f59e0b"
        else:
            risk_level = "🟢 Lower Risk"
            risk_color = "#10b981"
        
        # Performance Tier
        if roi_pred >= 4:
            performance_tier = "🚀 Strong Upside Potential"
            performance_color = "#10b981"
        elif roi_pred >= 2:
            performance_tier = "📈 Moderate Commercial Potential"
            performance_color = "#3b82f6"
        elif roi_pred >= 1:
            performance_tier = "⚖️ Break-Even Likely"
            performance_color = "#f59e0b"
        else:
            performance_tier = "⚠️ Financially Risky"
            performance_color = "#ef4444"
        
        # Break-Even Probability
        if roi_pred >= 1.2:
            break_even_probability = "High"
            break_even_color = "#10b981"
        elif roi_pred >= 1:
            break_even_probability = "Moderate"
            break_even_color = "#f59e0b"
        else:
            break_even_probability = "Low"
            break_even_color = "#ef4444"
        
        # Clustering
        cluster_features = np.array([[budget, popularity, rating_index, runtime, roi_pred]])
        scaled = scaler.transform(cluster_features)
        cluster = int(kmeans.predict(scaled)[0])
        
        # Platform strategy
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
        
        return jsonify({
            'success': True,
            'roi': round(roi_pred, 2),
            'roi_low': round(roi_low, 2),
            'roi_high': round(roi_high, 2),
            'roi_raw': round(roi_raw, 2),
            'adjusted': bool(abs(roi_raw - roi_pred) > 0.5),
            'budget': budget,
            'predicted_revenue': round(predicted_revenue, 2),
            'revenue_low': round(revenue_low, 2),
            'revenue_high': round(revenue_high, 2),
            'profit': round(profit, 2),
            'break_even': round(break_even, 2),
            # Scenario Forecasts
            'conservative_roi': round(conservative_roi, 2),
            'expected_roi': round(expected_roi, 2),
            'optimistic_roi': round(optimistic_roi, 2),
            'conservative_revenue': round(conservative_revenue, 2),
            'expected_revenue': round(expected_revenue, 2),
            'optimistic_revenue': round(optimistic_revenue, 2),
            # Performance Metrics
            'performance_tier': performance_tier,
            'performance_color': performance_color,
            'break_even_probability': break_even_probability,
            'break_even_color': break_even_color,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_score': risk_score,
            'cluster': cluster,
            'strategy': strategy,
            'strategy_desc': strategy_desc
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
