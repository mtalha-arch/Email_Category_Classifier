
import os
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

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
X = df["email_text"].apply(preprocess_text)
y = df["category"]


# Define algorithms
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC()
}


# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Evaluation metrics
scoring = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro"
]


print("\n========== 5-FOLD CROSS-VALIDATION ==========")

for name, classifier in models.items():

    # TF-IDF is fitted separately inside each fold
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", classifier)
    ])

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=scoring
    )

    print(f"\n{name}")

    print(
        "Average Accuracy:",
        f"{results['test_accuracy'].mean() * 100:.2f}%"
    )

    print(
        "Average Precision:",
        f"{results['test_precision_macro'].mean():.2f}"
    )

    print(
        "Average Recall:",
        f"{results['test_recall_macro'].mean():.2f}"
    )

    print(
        "Average F1-score:",
        f"{results['test_f1_macro'].mean():.2f}"
    )
