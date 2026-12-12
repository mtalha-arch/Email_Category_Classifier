
import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, classification_report

from src.text_preprocessor import preprocess_text


# Dataset location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "emails.csv")


# Load dataset
df = pd.read_csv(DATASET_PATH)

df = df.dropna(subset=["email_text", "category"])
df = df.drop_duplicates()

print("\nTotal Emails:", len(df))


# Preprocess email text
df["processed_text"] = df["email_text"].apply(preprocess_text)

X = df["processed_text"]
y = df["category"]


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Convert text into numerical features
vectorizer = TfidfVectorizer(ngram_range=(1, 2))

X_train_vectors = vectorizer.fit_transform(X_train)
X_test_vectors = vectorizer.transform(X_test)


# Algorithms for comparison
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC()
}


# Train and evaluate each model
print("\n========== ALGORITHM COMPARISON ==========")

for name, model in models.items():

    model.fit(X_train_vectors, y_train)

    predictions = model.predict(X_test_vectors)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{name}")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )
