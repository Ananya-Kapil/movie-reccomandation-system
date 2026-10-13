CineMatch is a content-based movie recommendation system built using Python, Pandas, and Scikit-learn. It recommends movies with similar genres by applying TF-IDF vectorization and Cosine Similarity on the MovieLens dataset.

✨ Features
🎥 Search movies by title
🤖 Content-based recommendation engine
📊 Uses TF-IDF for genre vectorization
📐 Computes similarity using Cosine Similarity
⚡ Fast command-line interface
🗂️ Built on the MovieLens dataset
🧠 How It Works
User enters a movie
        │
        ▼
Search movie in dataset
        │
        ▼
Convert genres into vectors (TF-IDF)
        │
        ▼
Calculate similarity scores
        │
        ▼
Sort movies by similarity
        │
        ▼
Display Top 5 Recommendations
🛠️ Tech Stack
Python
Pandas
Scikit-learn
TF-IDF Vectorizer
Cosine Similarity
MovieLens Dataset
📂 Project Structure
CineMatch/
│
├── data/
│   └── movies.csv
│
├── main.py
├── recommender.py
├── requirements.txt
└── README.md
🚀 Installation
Clone the repository:

git clone https://github.com/Ananya-Kapil/CineMatch.git
Move into the project directory:

cd CineMatch
Install dependencies:

pip install -r requirements.txt
Run the application:

python main.py
💻 Sample Output




```text ======================================== 🎬 Movie Recommendation System ========================================
Enter a movie name: Toy Story

Top 5 Recommendations

Toy Story 2 (1999)
A Bug's Life (1998)
Monsters, Inc. (2001)
Antz (1998)
Finding Nemo (2003)

---

## 📚 Dataset

This project uses the **MovieLens Latest Small Dataset**, which contains thousands of movies and their genres for building recommendation systems.

---

## 🎯 Learning Outcomes

Through this project, I learned:

- Content-Based Recommendation Systems
- Text Vectorization using TF-IDF
- Cosine Similarity
- Data Manipulation with Pandas
- Building a Python CLI application

---

## 🔮 Future Improvements

- 🎨 Streamlit Web Interface
- ⭐ Recommendations based on user ratings
- 🎭 Multi-feature recommendations (genres + tags + cast)
- 🔍 Smarter movie search with suggestions
- ❤️ Save favorite movies

---

## 👩‍💻 Author

**Ananya Kapil**

If you like this project, consider ⭐ starring the repository!

---
About

A content-based Movie Recommendation System that recommends similar movies using TF-IDF vectorization and cosine similarity. Built with Python, Pandas, and Scikit-learn using the MovieLens dataset, featuring a simple command-line interface for searching and exploring movie recommendations.

Resources
Readme
Activity
Stars
1 star
Watchers
0 watching
Forks
0 forks
Releases
No releases published
Create a new release
Packages
No packages published
Publish your first package
Contributors
1
 (1)
@Ananya-Kapil
Ananya-KapilAnanya Kapil
Languages
Python
100%
Suggested workflows
Based on your tech stack

Publish Python Package logo
Publish Python Package
Publish a Python Package to PyPI on release.
By GitHub Actions
Django logo
Django
Build and Test a Django Project
By GitHub Actions
Pylint logo
Pylint
Lint a Python application with pylint.
By GitHub Actions
More workflows
Footer
© 2026 GitHub, Inc.
Footer navigation
Terms
Privacy
Security