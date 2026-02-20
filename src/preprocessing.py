"""
Data Preprocessing Module for CineAI Project
This module handles data cleaning and preprocessing for movie datasets.
"""

import pandas as pd
import numpy as np
import ast
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, classification_report
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def extract_genres(text):
    genre_list = []
    for item in ast.literal_eval(text):
        genre_list.append(item['name'])
    return genre_list


def load_data():
    """Load movie datasets from CSV files."""
    # Load datasets
    tmdb = pd.read_csv("data/tmdb_movies.csv")
    imdb = pd.read_csv("data/imdb_movies.csv")

    print("TMDB Shape:", tmdb.shape)
    print("IMDb Shape:", imdb.shape)
    
    print("\nTMDB Columns:")
    print(tmdb.columns)

    print("\nIMDb Columns:")
    print(imdb.columns)
    
    return tmdb, imdb


def clean_data(tmdb, imdb):
    """Clean and preprocess the movie data."""
    # ---------------------------
    # TMDB CLEANING
    # ---------------------------

    # Keep only needed columns
    tmdb = tmdb[[
        'title',
        'budget',
        'revenue',
        'genres',
        'popularity',
        'runtime',
        'vote_average',
        'vote_count',
        'release_date'
    ]]

    # Remove missing values
    tmdb = tmdb.dropna()

    # Remove movies with 0 budget or 0 revenue
    tmdb = tmdb[(tmdb['budget'] > 0) & (tmdb['revenue'] > 0)]

    # Convert release_date to datetime
    tmdb['release_date'] = pd.to_datetime(tmdb['release_date'], errors='coerce')

    # Extract year & month
    tmdb['release_year'] = tmdb['release_date'].dt.year
    tmdb['release_month'] = tmdb['release_date'].dt.month

    # Clean genres column
    tmdb['genres'] = tmdb['genres'].apply(extract_genres)

    # Create ROI feature
    tmdb['ROI'] = tmdb['revenue'] / tmdb['budget']

    print("After cleaning TMDB shape:", tmdb.shape)
    
    print("\nTMDB Cleaned Preview:")
    print(tmdb.head())
    
    # ---------------------------
    # IMDb CLEANING
    # ---------------------------

    # Keep only required columns
    imdb = imdb[[
        'Series_Title',
        'Released_Year',
        'Runtime',
        'Genre',
        'IMDB_Rating',
        'Meta_score',
        'No_of_Votes',
        'Gross',
        'Director',
        'Star1',
        'Star2',
        'Star3'
    ]]

    # Rename columns for consistency
    imdb = imdb.rename(columns={
        'Series_Title': 'title',
        'Released_Year': 'release_year',
        'Runtime': 'runtime',
        'Genre': 'genres',
        'IMDB_Rating': 'imdb_rating',
        'Meta_score': 'meta_score',
        'No_of_Votes': 'vote_count',
        'Gross': 'revenue'
    })

    print("Initial IMDb shape:", imdb.shape)
    
    # Remove rows where revenue is missing
    imdb = imdb[imdb['revenue'].notna()]

    # Remove commas and convert to numeric
    imdb['revenue'] = imdb['revenue'].str.replace(',', '')
    imdb['revenue'] = pd.to_numeric(imdb['revenue'], errors='coerce')

    # Drop invalid revenue rows
    imdb = imdb.dropna(subset=['revenue'])
    
    # Remove "min" and convert to numeric
    imdb['runtime'] = imdb['runtime'].str.replace(' min', '')
    imdb['runtime'] = pd.to_numeric(imdb['runtime'], errors='coerce')
    
    # Clean release year
    imdb['release_year'] = pd.to_numeric(imdb['release_year'], errors='coerce')
    imdb = imdb.dropna(subset=['release_year'])
    
    print("\nIMDb Cleaned Shape:", imdb.shape)
    print("\nIMDb Cleaned Preview:")
    print(imdb.head())
    
    # ---------------------------
    # STANDARDIZE TITLES
    # ---------------------------

    tmdb['title'] = tmdb['title'].str.lower().str.strip()
    imdb['title'] = imdb['title'].str.lower().str.strip()
    
    # Find intersection
    common_titles = set(tmdb['title']).intersection(set(imdb['title']))

    print("Number of common movies:", len(common_titles))
    
    # Create combined dataset (only common movies)
    tmdb_common = tmdb[tmdb['title'].isin(common_titles)]
    imdb_common = imdb[imdb['title'].isin(common_titles)]

    # Merge only on title
    combined = pd.merge(
        tmdb_common,
        imdb_common[['title', 'imdb_rating', 'meta_score', 'release_year']],
        on='title',
        how='inner'
    )

    print("Combined dataset shape:", combined.shape)
    print(combined.head())
    
    print("\nCombined columns:")
    print(combined.columns)
    
    # If TMDB release_year is missing, use IMDb release_year
    combined['release_year'] = combined['release_year_x'].fillna(combined['release_year_y'])

    # Drop old columns
    combined = combined.drop(['release_year_x', 'release_year_y'], axis=1)
    
    # ---------------------------
    # PROFITABILITY CATEGORY
    # ---------------------------

    def profit_label(roi):
        if roi >= 3:
            return "Blockbuster"
        elif roi >= 1.5:
            return "Hit"
        elif roi >= 1:
            return "Average"
        else:
            return "Flop"

    combined['profit_category'] = combined['ROI'].apply(profit_label)

    print(combined['profit_category'].value_counts())
    
    # V2: Simplified 3-category system
    def profit_label_v2(roi):
        if roi >= 2.5:
            return "High"
        elif roi >= 1:
            return "Medium"
        else:
            return "Low"
    
    combined['profit_category_v2'] = combined['ROI'].apply(profit_label_v2)
    
    print(combined['profit_category_v2'].value_counts())
    
    # ---------------------------
    # REMOVE EXTREME ROI OUTLIERS
    # ---------------------------
    
    print(f"\nBefore ROI filtering: {len(combined)} movies")
    combined = combined[combined['ROI'] < 50]
    print(f"After ROI filtering (ROI < 50): {len(combined)} movies")
    
    # ---------------------------
    # RATING SCORE INDEX
    # ---------------------------

    combined['meta_score'] = combined['meta_score'].fillna(0)

    combined['rating_index'] = (
        (combined['vote_average'] * 0.4) +
        (combined['imdb_rating'] * 0.4) +
        (combined['meta_score'] / 10 * 0.2)
    )

    print(combined[['title', 'rating_index']].head())
    
    # Prepare genres for ML
    combined['genres'] = combined['genres'].apply(lambda x: " ".join(x))
    
    # Select final features
    final_df = combined[[
        'budget',
        'popularity',
        'runtime',
        'vote_average',
        'imdb_rating',
        'meta_score',
        'release_year',
        'ROI',
        'rating_index'
    ]]

    print("Final ML dataset shape:", final_df.shape)
    print(final_df.head())
    
    print(final_df.isnull().sum())
    
    # Log Transform ROI
    final_df["log_ROI"] = np.log1p(final_df["ROI"])
    
    # Train-Test Split
    X = final_df.drop(["ROI", "log_ROI"], axis=1)
    y = final_df["log_ROI"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training samples:", X_train.shape[0])
    print("Testing samples:", X_test.shape[0])
    
    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )

    model.fit(X_train, y_train)
    print("\nModel trained successfully!")
    
    # Evaluate Model
    predictions = model.predict(X_test)

    print("\nR2 Score:", r2_score(y_test, predictions))
    print("MAE:", mean_absolute_error(y_test, predictions))
    
    # Feature Importance
    feature_importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    print("\nFeature Importance:")
    print(feature_importance)
    
    # ---------------------------
    # CLASSIFICATION MODEL - PROFIT CATEGORY
    # ---------------------------
    
    # Features (exclude ROI & log_ROI)
    X_cls = combined[[
        'budget',
        'popularity',
        'runtime',
        'vote_average',
        'imdb_rating',
        'meta_score',
        'release_year',
        'rating_index'
    ]]

    y_cls = combined['profit_category_v2']

    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=42
    )

    print("\n--- CLASSIFICATION MODEL ---")
    print("Training samples:", X_train_cls.shape[0])
    print("Testing samples:", X_test_cls.shape[0])
    
    # Train Classifier
    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )

    clf.fit(X_train_cls, y_train_cls)

    print("Classification model trained!")
    
    # Evaluate Classifier
    y_pred_cls = clf.predict(X_test_cls)

    print("Accuracy:", accuracy_score(y_test_cls, y_pred_cls))
    print("\nClassification Report:\n")
    print(classification_report(y_test_cls, y_pred_cls))
    
    # ---------------------------
    # CLUSTERING PREPARATION
    # ---------------------------
    
    print("\n--- CLUSTERING PREPARATION ---")
    
    cluster_features = combined[[
        'budget',
        'popularity',
        'rating_index',
        'runtime',
        'ROI'
    ]]
    
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(cluster_features)
    
    print("Cluster features shape:", cluster_features.shape)
    print("Scaled features shape:", scaled_features.shape)
    
    # Apply KMeans Clustering (3 clusters for cleaner strategy)
    kmeans = KMeans(n_clusters=3, random_state=42)
    combined['cluster'] = kmeans.fit_predict(scaled_features)
    
    print("\nCluster distribution:")
    print(combined['cluster'].value_counts())
    
    # Analyze Cluster Profiles
    print("\n--- CLUSTER PROFILES ---")
    cluster_summary = combined.groupby('cluster')[[
        'budget',
        'popularity',
        'rating_index',
        'runtime',
        'ROI'
    ]].mean()
    
    print("\nCluster Summary (Mean Values):")
    print(cluster_summary)
    
    # ---------------------------
    # PLATFORM RECOMMENDATION LOGIC
    # ---------------------------
    
    def recommend_platform(cluster):
        if cluster == 2:
            return "Theatrical Global Release"
        elif cluster == 1:
            return "Streaming + Festival Strategy"
        else:
            return "Hybrid Release (Theatre + OTT)"
    
    combined['platform_strategy'] = combined['cluster'].apply(recommend_platform)
    
    print("\n--- PLATFORM STRATEGY RECOMMENDATIONS ---")
    print(combined[['title', 'cluster', 'platform_strategy']].head())
    
    # ---------------------------
    # SAVE TRAINED MODELS
    # ---------------------------
    
    print("\n--- SAVING MODELS ---")
    
    # Save ROI model
    with open("models/roi_model.pkl", "wb") as f:
        pickle.dump(model, f)
    
    # Save scaler
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    # Save clustering model
    with open("models/kmeans.pkl", "wb") as f:
        pickle.dump(kmeans, f)
    
    print("✅ Models saved successfully!")
    print("   - models/roi_model.pkl")
    print("   - models/scaler.pkl")
    print("   - models/kmeans.pkl")
    
    return tmdb, imdb


def main():
    """Main preprocessing pipeline."""
    tmdb, imdb = load_data()
    tmdb, imdb = clean_data(tmdb, imdb)


if __name__ == "__main__":
    main()
