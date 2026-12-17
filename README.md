# 🎬 CineMatch – Personalized Movie Recommendation System

CineMatch is a Netflix-inspired movie recommendation platform built with Python and Streamlit. It helps users discover movies through personalized recommendations based on movie similarity, saved ratings, and genre preferences.

## ✨ Features

- **User Authentication:** Register, log in, and manage individual accounts.
- **Personalized Recommendations:** Discover movies based on your ratings and preferences.
- **Hybrid Recommendation Engine:** Combines content-based filtering, collaborative filtering, SVD, and genre-based scoring.
- **Movie Search:** Search movies by title.
- **Genre Filtering:** Explore movies by genre.
- **Movie Information:** View posters, descriptions, release years, and ratings using TMDb metadata.
- **Movie Ratings:** Rate movies and save your ratings.
- **Favourite Genres:** Save and update your preferred genres.
- **Persistent Storage:** Store user accounts, ratings, and preferences using SQLite.

## 🧠 Recommendation System

CineMatch incorporates multiple recommendation techniques:

1. **Content-Based Filtering:** Uses TF-IDF and cosine similarity to identify movies with similar genres.
2. **Collaborative Filtering:** Uses similarities between users to generate recommendations.
3. **Singular Value Decomposition (SVD):** Uses matrix factorization to estimate user preferences.
4. **Genre-Based Recommendations:** Uses genre preferences to improve movie discovery.
5. **Personalized Scoring:** Uses ratings and saved genre preferences from individual CineMatch accounts.

The original MovieLens recommendation engine and the account-based CineMatch personalization system are separate components.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | TF-IDF and similarity calculations |
| Scikit-Surprise | Collaborative filtering and SVD |
| SQLite | User accounts, ratings, preferences |
| TMDb API | Movie posters and metadata |

## 📂 Project Structure

```text
CineMatch/
│
├── app.py
├── main.py
├── recommender.py
├── database.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── assets/
│
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   └── ...
│
└── test_*.py
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Ananya-Kapil/movie-reccomandation-system.git
```

### 2. Navigate to the project directory

```bash
cd movie-reccomandation-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure TMDb API

Create a `.streamlit/secrets.toml` file and add your TMDb API key:

```toml
TMDB_API_KEY = "your_tmdb_api_key"
```

Keep this file private. Never upload API keys or secrets to GitHub.

### 6. Run CineMatch

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Model Evaluation

The hybrid recommendation model was evaluated using a held-out test dataset.

| Metric | Result |
|---|---:|
| Precision@10 | 0.0664 |
| Recall@10 | 0.0581 |
| NDCG@10 | 0.0831 |
| Users Evaluated | 596 |

These results represent the offline hybrid model evaluation, not a live evaluation of individual CineMatch accounts.

## 🗄️ Database

CineMatch uses SQLite to store:

- User account information
- Securely hashed passwords
- Movie ratings
- Favourite genre preferences

Passwords are hashed using PBKDF2-HMAC-SHA256 with individual salts.

## 🧪 Testing

The project includes scripts for evaluating and testing:

- Hybrid recommendation performance
- SVD model performance
- Recommendation quality
- Rating functionality

## 🔮 Future Improvements

- Enhanced movie discovery interface
- Trailer integration
- My List and watchlist functionality
- Improved recommendation personalization
- Additional recommendation evaluation

## 👩‍💻 Author

**Ananya Kapil**

---


