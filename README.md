# 📖 StoryLens
### A Hybrid Short Story Recommendation System
**Team:** Muhammad Zyan · Khubaib Hassan · Syed Muhammad Ali  
**Course:** Data Science Lab — IDS Project

---

## 📁 Project Structure
```
StoryLens/
│
├── data/
│   ├── stories.csv        ← Project Gutenberg 1002 short stories
│   ├── Books.csv          ← Book-Crossing dataset
│   ├── Ratings.csv        ← Book-Crossing ratings
│   └── Users.csv          ← Book-Crossing users
│
├── models/                ← Auto-created when you train
│   └── svd_model.pkl
│
├── recommender.py         ← Core recommendation logic
├── app.py                 ← Streamlit web application
├── train_model.py         ← Run once to train SVD model
└── requirements.txt       ← Python dependencies
```

---

## ⚙️ Setup Instructions

### 1. Create & activate conda environment
```bash
conda create -n storylens python=3.10
conda activate storylens
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your datasets
Place these files in the `data/` folder:
- `stories.csv` (from Kaggle: shubchat/1002-short-stories-from-project-guttenberg)
- `Books.csv`, `Ratings.csv`, `Users.csv` (from Kaggle: [arashnic/book-recommendation-dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset))

### 4. Train the SVD model (run once)
```bash
python train_model.py
```

### 5. Launch the app
```bash
streamlit run app.py
```

---

## 🔬 How It Works

| Method | Technique | Use Case |
|---|---|---|
| Content-Based | TF-IDF + Cosine Similarity | Find stories similar to one you liked |
| Collaborative | SVD (Surprise library) | Recommendations based on user ratings |
| Hybrid | Weighted combination | Best of both worlds |
| Genre-Based | Keyword filter | Cold-start / new users |

---

## 📊 Evaluation Metrics
- Precision@K
- Recall@K  
- RMSE / MAE (for collaborative filtering)
- Coverage & Diversity Score
