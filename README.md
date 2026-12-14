# Movie Recommendation System using KNN

## About the Project
A basic content-based movie recommendation system built using Python and Scikit-learn. It recommends movies similar to a user's selected movie based on genre, release year, IMDb rating, and runtime.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- K-Nearest Neighbors (KNN)
- StandardScaler
- One-Hot Encoding

## How It Works
1. Loads and explores the movie dataset.
2. Checks for missing values and duplicate records.
3. Converts movie genres into numerical features using one-hot encoding.
4. Scales numerical features using StandardScaler.
5. Uses the KNN algorithm with Euclidean distance to find similar movies.
6. Displays the five nearest movie recommendations.

## Dataset Features
- Movie Title
- Genre
- Release Year
- IMDb Rating
- Runtime

## How to Run
1. Install the required libraries:
   `pip install pandas scikit-learn`
2. Run the Python script.
3. Enter a movie title when prompted.
4. Get five similar movie recommendations.

## Limitations
- Recommendations are based on genre and numerical features.
- The system does not analyze movie plots, descriptions, or user preferences.
- Recommendation quality depends on the dataset and selected features.

## Future Improvements
- Use TF-IDF to analyze movie descriptions.
- Include more movie features.
- Improve recommendation relevance.
