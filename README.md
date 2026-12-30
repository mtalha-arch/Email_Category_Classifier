# Email Category Classifier (PROJECT)

------------------------------------------
# Team Members                              
Muhammad Talha Shaikh (BSE-23S-143) (SE-8C)

Muhammad Hassan (BSE-23S-171) (SE-8C)

Course: NATURAL LANGUAGE PROCESSING
Instructor: Ma’am Mahnoor
Submission Date: 30 Dec 2026
------------------------------------------
# Work Distribution
1)Muhammad Talha Shaikh (BSE-23S-143)

-Dataset preparation and management.
-Text preprocessing using NLTK.
-TF-IDF feature extraction.
-Machine Learning model training.
-Algorithm comparison and model evaluation.
-Email prediction system development.
-Streamlit application development.

2)Muhammad Hassan (BSE-23S-171)

-Dataset checking and organization.
-Manual application testing.
-Recording test results.
-Collecting application screenshots.
-Helping prepare the project presentation.

-------------------------------------------

# Submission Links

# Interface Showcases (Screenshots)

Live Website: https://emailcategoryclassifier-nlpproject.streamlit.app/

Demo Video Link: https://drive.google.com/drive/folders/19rI5Gln9BUGPKXUkkbN4cWugBifRWPVc

GitHub Repository: https://github.com/mtalha-arch/Email_Category_Classifier

# 1. Main Interface (Homepage)
![](Screenshots/Home_page.png)

# 2. Work Email Prediction
![](Screenshots/Prediction_work.png)

# 3. Education Email Prediction
![](Screenshots/Prediction_education.png)

# 4. Personal Email Prediction
![](Screenshots/Prediction_personal.png)

# 5. Promotions Email Prediction
![](Screenshots/Prediction_promotions.png)

# Project Introduction
Email Category Classifier is a Python-based NLP and Machine Learning project. It identifies the category of an email based on its text.

The application classifies emails into four categories:
- Work
- Personal
- Education
- Promotions

## Project Objectives
- Understand and apply Natural Language Processing.
- Clean and preprocess email text.
- Convert text into numerical features using TF-IDF.
- Train and compare Machine Learning algorithms.
- Predict email categories through a simple web application.

## Technologies Used
- Python
- NLTK
- Pandas
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn

## NLP Techniques
- Text Cleaning
- Tokenization
- Stopword Removal
- Lemmatization
- TF-IDF Vectorization

Note: A separate stemming function is also implemented
for demonstration purposes but is not used in the main
prediction pipeline.

## Machine Learning Algorithms
The following algorithms are compared:
1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (SVM)

Logistic Regression is used in the application for email prediction.

## Dataset
The project uses a manually prepared dataset containing 160 email examples, with 40 examples in each category.

Categories:
- Work: 40 emails
- Personal: 40 emails
- Education: 40 emails
- Promotions: 40 emails

## Model Evaluation
The model was evaluated using an 80/20 train-test split and 5-fold stratified cross-validation.

- Logistic Regression test accuracy: 84.38%
- Logistic Regression average cross-validation accuracy: 85.62%

These results are based on the current dataset and may vary with different data.

## System Features
- Enter or paste email text.
- Click on Classify Email to Predict the email category.
- Display the model's estimated confidence.
- View the four available categories.
- Clear the email input.

- The application classifies manually entered email text.
- It does not directly connect to Gmail or Outlook.

## Project Structure
```text
Email_Category_Classifier/
├── dataset/
│   └── emails.csv
├── models/
│   └── email_classifier.pkl
├── results/
│   ├── confusion_matrix.png
│   └── manual_testing_results.csv
├── Screenshots/
│   ├── Home_page.png
│   ├── Model_comparison.png
│   ├── Model_Training_Testing.png
│   ├── Prediction_education.png
│   ├── Prediction_personal.png
│   ├── Prediction_promotions.png
│   ├── Prediction_work.png
│   ├── Run_command.png
│   ├── Upload_on_Github.png
├── src/
│   ├── email_predictor.py
│   ├── model_comparison.py
│   ├── model_training.py
│   ├── model_validation.py
│   ├── model_visualization.py
│   └── text_preprocessor.py
├── app.py
├── test_dataset.py
├── requirements.txt
└── README.md
```

## Installation and Setup

Note: An active internet connection may be required on the first run to download NLTK resources.

1. Download or clone the project repository.
2. Open the project folder in VS Code.
3. Create and activate a Python virtual environment.
4. Install the required libraries:

```bash
pip install -r requirements.txt
```

5. Train the model:

```bash
python -m src.model_training
```

6. Start the application:

```bash
python -m streamlit run app.py
```

7. Open the local URL displayed in the terminal.

## Results
The project includes a confusion matrix and manual testing results in the `results` folder.

## Limitations
The dataset is relatively small and manually prepared. A larger and more diverse dataset may improve the model's ability to classify different types of emails.

## Conclusion
This project classifies email text into four categories using NLP and Machine Learning. Users can enter or paste email text into the Streamlit application to receive a predicted category and estimated confidence score.
