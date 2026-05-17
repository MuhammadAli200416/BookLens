import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate
import joblib
import os

# ─────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────

def load_books(books_path="data/Books.csv", ratings_path="data/Ratings.csv"):
    """Load and clean the Book-Crossing books + ratings datasets."""
    books   = pd.read_csv(books_path,   encoding="latin-1", on_bad_lines="skip", low_memory=False)
    ratings = pd.read_csv(ratings_path, encoding="latin-1", on_bad_lines="skip")

    # Normalise column names
    books.columns   = books.columns.str.strip().str.lower().str.replace("-", "_").str.replace(" ", "_")
    ratings.columns = ratings.columns.str.strip().str.lower().str.replace("-", "_").str.replace(" ", "_")

    # Auto-detect column names
    isbn_b    = next((c for c in books.columns   if "isbn"      in c), None)
    title_c   = next((c for c in books.columns   if "title"     in c), None)
    author_c  = next((c for c in books.columns   if "author"    in c), None)
    year_c    = next((c for c in books.columns   if "year"      in c), None)
    pub_c     = next((c for c in books.columns   if "publisher" in c), None)
    img_c     = next((c for c in books.columns   if "image_url_l" in c or "image_url_m" in c), None)

    isbn_r    = next((c for c in ratings.columns if "isbn"      in c), None)
    user_r    = next((c for c in ratings.columns if "user"      in c), None)
    rating_r  = next((c for c in ratings.columns if "rating"    in c), None)

    books.rename(columns={
        isbn_b: "isbn", title_c: "title", author_c: "author",
        year_c: "year", pub_c: "publisher"
    }, inplace=True)
    if img_c:
        books.rename(columns={img_c: "image_url"}, inplace=True)

    ratings.rename(columns={user_r: "user_id", isbn_r: "isbn", rating_r: "rating"}, inplace=True)

    # Clean books
    books.dropna(subset=["isbn", "title"], inplace=True)
    books.drop_duplicates(subset=["isbn"], inplace=True)
    books["title"]     = books["title"].str.strip()
    books["author"]    = books["author"].fillna("Unknown").str.strip()
    books["year"]      = pd.to_numeric(books["year"], errors="coerce")
    books["publisher"] = books["publisher"].fillna("Unknown").str.strip()

    # Clean ratings — keep only explicit ratings 1-10
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings.dropna(subset=["rating"], inplace=True)
    ratings = ratings[ratings["rating"] > 0]

    # Merge ratings count into books
    rating_stats = ratings.groupby("isbn")["rating"].agg(
        avg_rating="mean", num_ratings="count"
    ).reset_index()
    books = books.merge(rating_stats, on="isbn", how="left")
    books["avg_rating"]  = books["avg_rating"].fillna(0).round(2)
    books["num_ratings"] = books["num_ratings"].fillna(0).astype(int)

    # Keep only books that have at least 1 rating for better recommendations
    rated_isbns = set(ratings["isbn"].unique())
    books = books[books["isbn"].isin(rated_isbns)]

    books.reset_index(drop=True, inplace=True)
    books["book_id"] = books.index

    print(f"✅ Loaded {len(books):,} books with ratings")
    print(f"   Unique authors:    {books['author'].nunique():,}")
    print(f"   Unique publishers: {books['publisher'].nunique():,}")
    return books, ratings


def load_ratings_only(ratings_path="data/Ratings.csv", books_path="data/Books.csv"):
    """Load merged ratings dataframe for collaborative filtering."""
    _, ratings_df = load_books(books_path, ratings_path)

    books = pd.read_csv(books_path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    books.columns = books.columns.str.strip().str.lower().str.replace("-", "_").str.replace(" ", "_")
    isbn_b  = next((c for c in books.columns if "isbn"  in c), None)
    title_c = next((c for c in books.columns if "title" in c), None)
    books.rename(columns={isbn_b: "isbn", title_c: "title"}, inplace=True)

    merged = ratings_df.merge(books[["isbn", "title"]], on="isbn", how="inner")
    user_counts = merged["user_id"].value_counts()
    merged = merged[merged["user_id"].isin(user_counts[user_counts >= 5].index)]
    return merged


# ─────────────────────────────────────────
#  CONTENT-BASED FILTERING
# ─────────────────────────────────────────

def build_content_model(books_df, cache_path="models/tfidf_matrix.npz"):
    """Build TF-IDF matrix — loads from cache if available."""
    import scipy.sparse as sp
    os.makedirs("models", exist_ok=True)
    vector_path = cache_path.replace(".npz", "_vectorizer.pkl")

    if os.path.exists(cache_path) and os.path.exists(vector_path):
        print("Loading TF-IDF matrix from cache...")
        tfidf        = joblib.load(vector_path)
        tfidf_matrix = sp.load_npz(cache_path)
        return tfidf, tfidf_matrix

    print("Building TF-IDF matrix (first time only)...")
    books_df = books_df.copy()
    books_df["features"] = (
        books_df["title"].fillna("") + " " +
        books_df["author"].fillna("") + " " +
        books_df["publisher"].fillna("")
    )
    tfidf        = TfidfVectorizer(stop_words="english", max_features=8000, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(books_df["features"])
    sp.save_npz(cache_path, tfidf_matrix)
    joblib.dump(tfidf, vector_path)
    print("TF-IDF matrix cached!")
    return tfidf, tfidf_matrix


def content_based_recommend(title, books_df, tfidf_matrix, top_n=10):
    """Return top_n most similar books using cosine similarity."""
    title_lower = title.strip().lower()
    matches = books_df[books_df["title"].str.lower() == title_lower]

    if matches.empty:
        books_df = books_df.copy()
        books_df["_sim"] = books_df["title"].str.lower().apply(
            lambda t: len(set(t.split()) & set(title_lower.split()))
        )
        matches = books_df.nlargest(1, "_sim")

    idx = matches.index[0]
    sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_scores[idx] = 0

    top_indices = sim_scores.argsort()[::-1][:top_n]
    results = books_df.iloc[top_indices][["title", "author", "publisher", "year", "avg_rating", "num_ratings"]].copy()
    results["similarity_score"] = sim_scores[top_indices].round(3)
    results.reset_index(drop=True, inplace=True)
    return results


# ─────────────────────────────────────────
#  COLLABORATIVE FILTERING (SVD)
# ─────────────────────────────────────────

def build_collab_model(ratings_df, model_path="models/svd_model.pkl"):
    """Train SVD model on user-book ratings and save to disk."""
    os.makedirs("models", exist_ok=True)
    reader   = Reader(rating_scale=(1, 10))
    data     = Dataset.load_from_df(ratings_df[["user_id", "isbn", "rating"]], reader)
    model    = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
    cross_validate(model, data, measures=["RMSE", "MAE"], cv=3, verbose=True)
    trainset = data.build_full_trainset()
    model.fit(trainset)
    joblib.dump(model, model_path)
    print(f"✅ SVD model saved to {model_path}")
    return model


def load_collab_model(model_path="models/svd_model.pkl"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train_model.py first.")
    return joblib.load(model_path)


def collab_recommend(user_id, ratings_df, books_df, svd_model, top_n=10):
    """Predict ratings for unread books and return top_n recommendations."""
    rated_isbns = set(ratings_df[ratings_df["user_id"] == user_id]["isbn"])
    all_isbns   = books_df["isbn"].unique()
    unrated     = [i for i in all_isbns if i not in rated_isbns]

    predictions = [(isbn, svd_model.predict(user_id, isbn).est) for isbn in unrated[:5000]]
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_isbns = [p[0] for p in predictions[:top_n]]

    isbn_map = books_df.set_index("isbn")[["title", "author", "year"]].to_dict("index")
    pred_map = dict(predictions)
    results = []
    for isbn in top_isbns:
        info = isbn_map.get(isbn, {"title": "Unknown", "author": "Unknown", "year": None})
        results.append({
            "title":            info["title"],
            "author":           info["author"],
            "year":             info["year"],
            "predicted_rating": round(pred_map[isbn], 2)
        })
    return pd.DataFrame(results)


# ─────────────────────────────────────────
#  HYBRID RECOMMENDER
# ─────────────────────────────────────────

def hybrid_recommend(title, books_df, tfidf_matrix, top_n=10):
    """Content-based hybrid recommendation."""
    cb = content_based_recommend(title, books_df, tfidf_matrix, top_n=top_n * 2)
    cb["score"] = (cb["similarity_score"] * 10).round(2)
    cb = cb.sort_values("score", ascending=False).head(top_n)
    cb.reset_index(drop=True, inplace=True)
    return cb[["title", "author", "year", "avg_rating", "score"]]


# ─────────────────────────────────────────
#  AUTHOR-BASED (cold start)
# ─────────────────────────────────────────

def author_recommend(author, books_df, top_n=10):
    """Return top_n books by a given author, sorted by avg rating."""
    mask = books_df["author"].str.lower().str.contains(author.strip().lower(), na=False)
    results = books_df[mask].sort_values("avg_rating", ascending=False)
    results = results[["title", "author", "year", "avg_rating", "num_ratings"]].head(top_n)
    results.reset_index(drop=True, inplace=True)
    return results


def get_all_authors(books_df, top_n=200):
    """Return top authors by number of books."""
    return sorted(books_df[books_df["author"] != "Unknown"]["author"].value_counts().head(top_n).index.tolist())


def get_all_titles(books_df):
    """Return sorted list of all book titles."""
    return sorted(books_df["title"].dropna().unique().tolist())


def get_popular_books(books_df, top_n=10):
    """Return top books by number of ratings."""
    return books_df[books_df["num_ratings"] >= 10].sort_values(
        "avg_rating", ascending=False
    )[["title", "author", "year", "avg_rating", "num_ratings"]].head(top_n)