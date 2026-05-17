import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from recommender import (
    load_books, build_content_model, hybrid_recommend,
    author_recommend, get_all_authors, get_all_titles, get_popular_books,
    load_collab_model, collab_recommend, load_ratings_only
)

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(page_title="BookLens", page_icon="📚", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=Source+Sans+3:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'Source Sans 3', sans-serif; }
h1, h2, h3 { font-family: 'Playfair Display', serif !important; }
.book-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #e8b86d33;
    border-left: 4px solid #e8b86d;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
    transition: transform 0.2s;
}
.book-card:hover { transform: translateX(4px); }
.book-title { font-family: 'Playfair Display', serif; font-size: 1.1rem; color: #e8b86d; margin: 0 0 4px 0; }
.book-meta  { font-size: 0.85rem; color: #a0aec0; margin: 0; }
.score-badge {
    background: #e8b86d22; color: #e8b86d;
    border: 1px solid #e8b86d55; border-radius: 20px;
    padding: 2px 10px; font-size: 0.8rem; float: right;
}
.hero-text { font-family: 'Playfair Display', serif; font-size: 3rem; color: #e8b86d; text-align: center; margin-bottom: 0; }
.hero-sub  { text-align: center; color: #718096; font-size: 1.1rem; margin-top: 4px; margin-bottom: 2rem; }
.stat-box  { background: #1a1a2e; border: 1px solid #e8b86d33; border-radius: 8px; padding: 20px; text-align: center; }
.stat-number { font-family: 'Playfair Display', serif; font-size: 2rem; color: #e8b86d; }
.stat-label  { color: #718096; font-size: 0.85rem; }
.section-header { color: #e8b86d; font-family: 'Playfair Display', serif; border-bottom: 1px solid #e8b86d33; padding-bottom: 8px; margin-bottom: 16px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 BookLens")
    st.markdown("*Your personal book recommendation guide*")
    st.divider()
    page = st.radio("Navigate", [
        "🏠 Home", "🔍 Recommend by Book",
        "👤 Recommend by Author", "👥 Collaborative Filtering", "📊 Explore Data"
    ], label_visibility="collapsed")
    st.divider()
    st.markdown(
        """
        <div style='
            background-color: #262730; 
            border-radius: 10px; 
            padding: 18px; 
            border: 1px solid #4A5568; 
            text-align: center;
            margin-top: 10px;
        '>
            <div style='font-weight: bold; font-size: 1.3rem; color: #EDF2F7; margin-bottom: 14px;'>
                IDS Lab Project
            </div>
            <div style='font-size: 0.95em; color: #CBD5E0; line-height: 1.7;'>
                <span style='font-weight: bold; color: #FFFFFF; display: block; margin-bottom: 8px; font-size: 1.05em;'>Team Members</span>
                Syed Muhammad Ali <span style='color: #A0AEC0; font-size: 0.9em;'>(02-134232-062)</span><br>
                Muhammad Zyan <span style='color: #A0AEC0; font-size: 0.9em;'>(02-134232-032)</span><br>
                Khubaib Hassan <span style='color: #A0AEC0; font-size: 0.9em;'>(02-134232-083)</span>
            </div>
        </div>
        """, 
        unsafe_allow_html=True
    )
    
# ─────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────
@st.cache_data(show_spinner="Loading books dataset...")
def load_data():
    books, ratings = load_books("data/Books.csv", "data/Ratings.csv")
    return books, ratings

@st.cache_resource(show_spinner="Building recommendation model...")
def build_model(books):
    return build_content_model(books)

try:
    books_df, ratings_df = load_data()
    tfidf, tfidf_matrix  = build_model(books_df)
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error(f"⚠️ Error loading data: {e}")

# ─────────────────────────────────────────
#  HOME
# ─────────────────────────────────────────
if page == "🏠 Home":
    st.markdown('<p class="hero-text">📚 BookLens</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">A Hybrid Book Recommendation System — IDS Lab Project</p>', unsafe_allow_html=True)

    if data_loaded:
        col1, col2, col3, col4 = st.columns(4)
        stats = [
            (f"{len(books_df):,}",              "Books"),
            (f"{books_df['author'].nunique():,}","Unique Authors"),
            (f"{len(ratings_df):,}",             "User Ratings"),
            (f"{ratings_df['user_id'].nunique():,}", "Active Users"),
        ]
        for col, (num, label) in zip([col1,col2,col3,col4], stats):
            with col:
                st.markdown(f'<div class="stat-box"><div class="stat-number">{num}</div><div class="stat-label">{label}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🔥 Most Popular Books")
        popular = get_popular_books(books_df, top_n=5)
        for i, (_, row) in enumerate(popular.iterrows()):
            yr = int(row['year']) if pd.notna(row['year']) else "N/A"
            st.markdown(f"""
            <div class="book-card">
                <span class="score-badge">⭐ {row['avg_rating']} ({row['num_ratings']:,} ratings)</span>
                <p class="book-title">{i+1}. {row['title']}</p>
                <p class="book-meta">✍️ {row['author']} &nbsp;&nbsp; 📅 {yr}</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        with c1: st.info("**📝 Content-Based**\n\nFinds books similar to one you liked using TF-IDF and Cosine Similarity on title, author and publisher.")
        with c2: st.info("**👥 Collaborative**\n\nUses SVD matrix factorization on 1M+ user ratings to recommend books liked by similar users.")
        with c3: st.info("**🔀 Hybrid**\n\nCombines both approaches to overcome cold-start and sparsity problems.")

# ─────────────────────────────────────────
#  RECOMMEND BY BOOK
# ─────────────────────────────────────────
elif page == "🔍 Recommend by Book":
    st.markdown('<h2 class="section-header">Find Similar Books</h2>', unsafe_allow_html=True)

    if data_loaded:
        all_titles = get_all_titles(books_df)
        col1, col2 = st.columns([3, 1])
        with col1:
            selected = st.selectbox("Select a book you enjoyed:", options=all_titles)
        with col2:
            top_n = st.slider("Recommendations", 5, 50, 10)

        if st.button("🔍 Get Recommendations", use_container_width=True):
            with st.spinner("Finding similar books..."):
                results = hybrid_recommend(selected, books_df, tfidf_matrix, top_n=top_n)
            st.markdown(f"#### Books similar to *{selected}*")
            for i, (_, row) in enumerate(results.iterrows()):
                yr = int(row['year']) if pd.notna(row['year']) else "N/A"
                st.markdown(f"""
                <div class="book-card">
                    <span class="score-badge">Score: {row['score']}</span>
                    <p class="book-title">{i+1}. {row['title']}</p>
                    <p class="book-meta">✍️ {row['author']} &nbsp;&nbsp; 📅 {yr} &nbsp;&nbsp; ⭐ {row['avg_rating']}</p>
                </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  RECOMMEND BY AUTHOR
# ─────────────────────────────────────────
elif page == "👤 Recommend by Author":
    st.markdown('<h2 class="section-header">Browse by Author</h2>', unsafe_allow_html=True)
    st.markdown("*Discover all books by your favourite author*")

    if data_loaded:
        authors = get_all_authors(books_df)
        col1, col2 = st.columns([3, 1])
        with col1:
            selected_author = st.selectbox("Choose an author:", options=authors)
        with col2:
            top_n = st.slider("Number of books", 5, 50, 10)

        if st.button("👤 Browse Books", use_container_width=True):
            results = author_recommend(selected_author, books_df, top_n=top_n)
            if results.empty:
                st.warning(f"No books found for: **{selected_author}**")
            else:
                st.markdown(f"#### Books by *{selected_author}*")
                for i, (_, row) in enumerate(results.iterrows()):
                    yr = int(row['year']) if pd.notna(row['year']) else "N/A"
                    st.markdown(f"""
                    <div class="book-card">
                        <span class="score-badge">⭐ {row['avg_rating']} ({row['num_ratings']:,} ratings)</span>
                        <p class="book-title">{i+1}. {row['title']}</p>
                        <p class="book-meta">📅 {yr}</p>
                    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  COLLABORATIVE FILTERING
# ─────────────────────────────────────────
elif page == "👥 Collaborative Filtering":
    st.markdown('<h2 class="section-header">Collaborative Filtering</h2>', unsafe_allow_html=True)
    st.markdown("*Recommendations based on what similar users enjoyed*")

    if data_loaded:
        if not os.path.exists("models/svd_model.pkl"):
            st.warning("⚠️ SVD model not trained yet. Run `python train_model.py` in your terminal first.")
        else:
            sample_users = ratings_df["user_id"].value_counts().head(100).index.tolist()
            col1, col2 = st.columns([3, 1])
            with col1:
                user_id = st.selectbox("Select a User ID:", options=sample_users)
            with col2:
                top_n = st.slider("Recommendations", 5, 50, 10)

            if st.button("👥 Get Recommendations", use_container_width=True):
                with st.spinner("Running SVD model..."):
                    svd_model = load_collab_model()
                    results   = collab_recommend(user_id, ratings_df, books_df, svd_model, top_n=top_n)
                st.markdown(f"#### Top picks for User {user_id}")
                for i, (_, row) in enumerate(results.iterrows()):
                    yr = int(row['year']) if pd.notna(row['year']) else "N/A"
                    st.markdown(f"""
                    <div class="book-card">
                        <span class="score-badge">Predicted: {row['predicted_rating']}/10</span>
                        <p class="book-title">{i+1}. {row['title']}</p>
                        <p class="book-meta">✍️ {row['author']} &nbsp;&nbsp; 📅 {yr}</p>
                    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  EXPLORE DATA
# ─────────────────────────────────────────
elif page == "📊 Explore Data":
    st.markdown('<h2 class="section-header">Explore the Dataset</h2>', unsafe_allow_html=True)

    if data_loaded:
        tab1, tab2, tab3, tab4 = st.tabs(["Top Authors", "Publication Years", "Rating Distribution", "Word Cloud"])

        with tab1:
            st.markdown("#### Top 15 Most Published Authors")
            top_authors = books_df[books_df["author"] != "Unknown"]["author"].value_counts().head(15)
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor("#0f0e17")
            ax.set_facecolor("#1a1a2e")
            ax.barh(top_authors.index[::-1], top_authors.values[::-1], color="#e8b86d")
            ax.set_xlabel("Number of Books", color="#a0aec0")
            ax.tick_params(colors="#a0aec0")
            for spine in ax.spines.values(): spine.set_edgecolor("#e8b86d33")
            st.pyplot(fig)

        with tab2:
            st.markdown("#### Books Published per Decade")
            books_df["decade"] = (books_df["year"] // 10 * 10).astype("Int64")
            decade_counts = books_df["decade"].value_counts().sort_index()
            decade_counts = decade_counts[(decade_counts.index >= 1900) & (decade_counts.index <= 2010)]
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            fig2.patch.set_facecolor("#0f0e17")
            ax2.set_facecolor("#1a1a2e")
            ax2.bar(decade_counts.index.astype(str), decade_counts.values, color="#6d9ee8")
            ax2.set_xlabel("Decade", color="#a0aec0")
            for spine2 in ax2.spines.values(): spine2.set_edgecolor("#e8b86d33")
            ax2.yaxis.label.set_color("#a0aec0")
            [ax2.text(p.get_x() + p.get_width()/2, p.get_height() + 10, str(int(p.get_height())), ha="center", color="#a0aec0", fontsize=8) for p in ax2.patches]
            ax2.set_ylabel("Number of Books", color="#a0aec0")
            ax2.tick_params(colors="#a0aec0", axis="x", rotation=45)
            for spine in ax2.spines.values(): spine.set_edgecolor("#e8b86d33")
            st.pyplot(fig2)

        with tab3:
            st.markdown("#### Rating Distribution (1–10)")
            rating_counts = ratings_df["rating"].value_counts().sort_index()
            fig3, ax3 = plt.subplots(figsize=(10, 5))
            fig3.patch.set_facecolor("#0f0e17")
            ax3.set_facecolor("#1a1a2e")
            ax3.bar(rating_counts.index, rating_counts.values, color="#e86d9e")
            ax3.set_xlabel("Rating", color="#a0aec0")
            ax3.set_ylabel("Number of Ratings", color="#a0aec0")
            ax3.set_xticks(range(1, 11))
            ax3.tick_params(colors="#a0aec0")
            for spine in ax3.spines.values(): spine.set_edgecolor("#e8b86d33")
            st.pyplot(fig3)

        with tab4:
            st.markdown("#### Word Cloud of Book Titles")
            text = " ".join(books_df["title"].dropna().tolist())
            wc = WordCloud(width=900, height=400, background_color="#0f0e17",
                           colormap="YlOrBr", max_words=150).generate(text)
            fig4, ax4 = plt.subplots(figsize=(12, 5))
            fig4.patch.set_facecolor("#0f0e17")
            ax4.imshow(wc, interpolation="bilinear")
            ax4.axis("off")
            st.pyplot(fig4)

        st.markdown("#### Raw Data Preview")
        st.dataframe(books_df[["title","author","year","publisher","avg_rating","num_ratings"]].head(20), use_container_width=True)