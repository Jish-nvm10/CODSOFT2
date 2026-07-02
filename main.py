import os
import kagglehub
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

path = kagglehub.dataset_download("adrianmcmahon/imdb-india-movies")
print("Dataset downloaded to:", path)

csv_file = None
for file in os.listdir(path):
    if file.endswith(".csv"):
        csv_file = os.path.join(path, file)
        break

df = pd.read_csv(csv_file, encoding="latin1")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

df = df[["Genre", "Director", "Actor 1", "Rating"]]

df["Genre"] = df["Genre"].fillna("Unknown")
df["Director"] = df["Director"].fillna("Unknown")
df["Actor 1"] = df["Actor 1"].fillna("Unknown")

df = df.dropna(subset=["Rating"])

X = df[["Genre", "Director", "Actor 1"]]
y = df["Rating"]

preprocessor = ColumnTransformer(
    transformers=[
        ("genre", TfidfVectorizer(), "Genre"),
        ("director", OneHotEncoder(handle_unknown="ignore"), ["Director"]),
        ("actor", OneHotEncoder(handle_unknown="ignore"), ["Actor 1"])
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance")

print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

new_movie = pd.DataFrame({
    "Genre": ["Drama"],
    "Director": ["Sanjay Leela Bhansali"],
    "Actor 1": ["Shah Rukh Khan"]
})

predicted_rating = model.predict(new_movie)

print("\nPredicted Rating:", round(predicted_rating[0], 2))
