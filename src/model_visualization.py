
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from src.text_preprocessor import preprocess_text


# Project directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "emails.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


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


# Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectors, y_train)


# Predict test emails
predictions = model.predict(X_test_vectors)


# Generate confusion matrix
labels = ["Education", "Personal", "Promotions", "Work"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)


# Create results folder
os.makedirs(RESULTS_DIR, exist_ok=True)


# Display confusion matrix
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Email Classification - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.tight_layout()


# Save visualization
output_path = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.png"
)

plt.savefig(output_path, dpi=300)

print("\nConfusion Matrix:")
print(cm)

print("\nVisualization saved successfully!")
print("Saved location:", output_path)


# Show graph
plt.show()
