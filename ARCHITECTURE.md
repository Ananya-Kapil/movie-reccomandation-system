# CineMatch – System Architecture Documentation

## 1. System Overview

CineMatch is a personalized movie recommendation platform developed using Python and Streamlit. It combines a web interface, recommendation engine, SQLite database, MovieLens dataset and TMDb API.

## 2. System Architecture

The following diagram illustrates how the major components interact.

```mermaid
flowchart TD
    U["User"]
    UI["Streamlit Frontend<br/>app.py"]
    REC["Recommendation Engine<br/>recommender.py"]
    DBL["Database Layer<br/>database.py"]
    SQL[("SQLite Database<br/>Users, Ratings, Preferences")]
    ML[("MovieLens Dataset<br/>Movies & Ratings")]
    TMDB["TMDb API<br/>Posters & Movie Metadata"]

    U --> UI
    UI --> REC
    UI --> DBL
    DBL --> SQL
    REC --> ML
    REC --> DBL
    UI --> TMDB
    TMDB --> UI
    REC --> UI
```

### Component Description

- **Streamlit Frontend:** Provides the user interface for authentication, movie discovery, ratings and recommendations.
- **Recommendation Engine:** Processes movie data and generates recommendations.
- **Database Layer:** Handles registration, authentication, ratings and genre preferences.
- **SQLite Database:** Stores user information and personal preferences.
- **MovieLens Dataset:** Provides movie and rating data for the recommendation models.
- **TMDb API:** Provides movie posters and metadata.

## 3. Recommendation Workflow

CineMatch generates account-based personalized recommendations using movie similarity, saved ratings and genre preferences.

```mermaid
flowchart TD
    A["User logs in"]
    B["Select a movie"]
    C["Load saved ratings"]
    D["Load favourite genres"]
    E["Calculate content similarity"]
    F["Calculate rating-based scores"]
    G["Calculate genre preference scores"]
    H["Combine recommendation scores"]
    I["Exclude already-rated movies"]
    J["Rank candidate movies"]
    K["Display Top 10 Recommendations"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K
```

### Recommendation Techniques

1. Content-based filtering using TF-IDF and cosine similarity.
2. Rating-based personalization using saved user ratings.
3. Genre-based personalization using saved genre preferences.
4. Hybrid recommendation techniques using the separate MovieLens recommendation pipeline, including collaborative filtering and SVD.

**Note:** The account-based CineMatch recommendation function and the MovieLens hybrid evaluation pipeline are separate components.

## 4. Database Design

CineMatch uses SQLite to maintain user accounts, movie ratings and favourite genres.

```mermaid
erDiagram
    USERS ||--o{ RATINGS : gives
    USERS ||--o{ PREFERENCES : saves

    USERS {
        INTEGER user_id PK
        TEXT username UK
        TEXT password_hash
        TEXT password_salt
        TIMESTAMP created_at
    }

    RATINGS {
        INTEGER rating_id PK
        INTEGER user_id FK
        INTEGER movie_id
        REAL rating
        TIMESTAMP rated_at
    }

    PREFERENCES {
        INTEGER preference_id PK
        INTEGER user_id FK
        TEXT genre
    }
```

### Database Tables

| Table | Purpose |
|---|---|
| Users | Stores account credentials and user information |
| Ratings | Stores movie ratings submitted by users |
| Preferences | Stores users' favourite genres |

### Relationships

- One user can submit multiple movie ratings.
- One user can save multiple genre preferences.
- Each rating and preference belongs to a user.

## 5. Technology Stack

| Technology | Application |
|---|---|
| Python | Backend development |
| Streamlit | Web interface |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Content-based recommendation |
| Scikit-Surprise | SVD and collaborative filtering |
| SQLite | Database management |
| TMDb API | Movie metadata and posters |

## 6. Conclusion

The CineMatch architecture integrates recommendation algorithms, user-specific data storage and an interactive web interface to provide a personalized movie discovery experience.
