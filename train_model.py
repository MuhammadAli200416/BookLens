from recommender import load_ratings_only, build_collab_model

print("Loading ratings data...")
ratings_df = load_ratings_only("data/Ratings.csv", "data/Books.csv")
print(f"Loaded {len(ratings_df):,} ratings from {ratings_df['user_id'].nunique():,} users")

print("\nTraining SVD model (this may take a few minutes)...")
model = build_collab_model(ratings_df, model_path="models/svd_model.pkl")
print("\nDone! You can now run: streamlit run app.py")