
import os
import pickle

from src.text_preprocessor import preprocess_text


# Find the saved model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "email_classifier.pkl"
)


def load_model():

    """Load the trained model and TF-IDF vectorizer."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Please train the model first."
        )

    with open(MODEL_PATH, "rb") as file:
        saved_data = pickle.load(file)

    return saved_data["model"], saved_data["vectorizer"]


def predict_email(email_text):

    """Predict the category of an email."""

    if not email_text or not email_text.strip():
        raise ValueError("Please enter some email text.")

    # Load trained model
    model, vectorizer = load_model()

    # Preprocess input email
    processed_email = preprocess_text(email_text)

    # Convert email into numerical features
    email_vector = vectorizer.transform([processed_email])

    # Predict category
    prediction = model.predict(email_vector)[0]

    # Get model probability
    probabilities = model.predict_proba(email_vector)[0]

    confidence = max(probabilities) * 100

    return prediction, confidence


# Run a sample prediction when executed directly
if __name__ == "__main__":

    sample_email = (
        "Please attend the project meeting tomorrow at 10 AM"
    )

    category, confidence = predict_email(sample_email)

    print("\n========== EMAIL PREDICTION ==========")
    print("Email:", sample_email)
    print("Predicted Category:", category)
    print(f"Model Confidence: {confidence:.2f}%")
