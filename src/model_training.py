
import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.text_preprocessor import preprocess_text


# Project directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "emails.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "email_classifier.pkl")


def train_model():

    print("\nLoading email dataset...")

    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    # Remove missing and duplicate records
    df = df.dropna(subset=["email_text", "category"])
    df = df.drop_duplicates()

    print("Dataset loaded successfully!")
    print("Total emails:", len(df))

    # Preprocess email text
    print("\nPreprocessing emails...")

    df["processed_text"] = df["email_text"].apply(preprocess_text)

    # Separate input and output
    X = df["processed_text"]
    y = df["category"]

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining emails:", len(X_train))
    print("Testing emails:", len(X_test))

    # Convert text into numerical features
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)

    # Initialize and train Logistic Regression model
    print("\nTraining Logistic Regression model...")

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vectors, y_train)

    # Make predictions
    predictions = model.predict(X_test_vectors)

    # Evaluate model
    accuracy = accuracy_score(y_test, predictions)

    print("\n========== MODEL RESULTS ==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    # print(classification_report(y_test, predictions, zero_division=0))
    print("\nClassification Report:")

    print(
    classification_report(
        y_test,
        predictions,
        labels=["Education", "Personal", "Promotions", "Work"],
        target_names=["Education", "Personal", "Promotions", "Work"],
        zero_division=0
    )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Create models folder if it does not exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save model and vectorizer together
    with open(MODEL_PATH, "wb") as file:
        pickle.dump(
            {
                "model": model,
                "vectorizer": vectorizer
            },
            file
        )

    print("\nModel saved successfully!")
    print("Saved location:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
