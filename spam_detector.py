"""
SMS Spam Detection Using Natural Language Processing
Author: Add your group members' names here

This program:
1. Downloads the SMS Spam Collection dataset from the UCI repository.
2. Cleans and preprocesses messages using NLTK.
3. Converts text into TF-IDF numerical features.
4. Trains a Multinomial Naive Bayes classifier.
5. Evaluates the model and lets the user test custom messages.
"""

import re
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ----------------------------- File locations -----------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
DATASET_FILE = DATA_DIR / "SMSSpamCollection"
ZIP_FILE = DATA_DIR / "sms_spam_collection.zip"
MODEL_FILE = MODEL_DIR / "spam_classifier.joblib"

# Official UCI Machine Learning Repository dataset.
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/228/"
    "sms+spam+collection.zip"
)


# ----------------------------- NLTK setup ---------------------------------

def download_nltk_resources():
    """Download the language resources needed for preprocessing."""
    resources = ["stopwords", "wordnet", "omw-1.4"]

    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as error:
            print(f"Could not download NLTK resource '{resource}': {error}")
            raise


download_nltk_resources()

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
STEMMER = PorterStemmer()


# ----------------------------- Dataset setup ------------------------------

def download_dataset():
    """Download and extract the SMS Spam Collection dataset if needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DATASET_FILE.exists():
        print("Dataset already exists.")
        return

    print("Downloading SMS Spam Collection dataset...")
    try:
        urlretrieve(DATASET_URL, ZIP_FILE)

        with zipfile.ZipFile(ZIP_FILE, "r") as archive:
            archive.extractall(DATA_DIR)

        if not DATASET_FILE.exists():
            raise FileNotFoundError(
                "The expected SMSSpamCollection file was not found "
                "inside the downloaded ZIP file."
            )

        print("Dataset downloaded and extracted successfully.")

    except Exception as error:
        print("\nDataset download failed.")
        print("Check your internet connection and run the program again.")
        raise error


def load_dataset():
    """Read the tab-separated dataset and keep only required columns."""
    download_dataset()

    data = pd.read_csv(
        DATASET_FILE,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1",
    )

    data = data[["label", "message"]].dropna()
    data["label"] = data["label"].str.strip().str.lower()
    data = data[data["label"].isin(["ham", "spam"])]

    print(f"\nTotal messages in dataset: {len(data)}")
    print("\nClass distribution:")
    print(data["label"].value_counts())

    return data


# ----------------------------- Text preprocessing ------------------------

def preprocess_text(message):
    """
    Apply basic NLP preprocessing:
    - Convert text to lowercase.
    - Tokenize text using a regular expression.
    - Remove English stopwords.
    - Apply lemmatization.
    - Apply stemming.
    """
    message = str(message).lower()

    # Tokenization: split text into words.
    tokens = re.findall(r"\b[a-z]+\b", message)

    processed_tokens = []

    for word in tokens:
        # Stopword removal: remove common words such as 'the' and 'is'.
        if word not in STOP_WORDS:
            # Lemmatization: convert a word to its dictionary base form.
            word = LEMMATIZER.lemmatize(word)

            # Stemming: reduce a word to its root/stem form.
            word = STEMMER.stem(word)

            processed_tokens.append(word)

    return " ".join(processed_tokens)


# ----------------------------- Model training -----------------------------

def train_and_evaluate(data):
    """Split the data, train the classifier, and display evaluation results."""
    X = data["message"]
    y = data["label"]

    # Keep some messages aside for testing the model on unseen data.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # TF-IDF converts text into numerical features.
    # The preprocessing function runs before TF-IDF tokenizes each message.
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocess_text,
                    lowercase=False,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            ("classifier", MultinomialNB()),
        ]
    )

    print("\nTraining the Naive Bayes model...")
    model.fit(X_train, y_train)

    # Predict labels for messages that were not used during training.
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 55)
    print("MODEL EVALUATION")
    print("=" * 55)
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=["ham", "spam"],
            target_names=["Ham (Normal)", "Spam"],
            zero_division=0,
        )
    )

    print("Confusion Matrix (rows = actual, columns = predicted):")
    print("Label order: Ham, Spam")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))

    # Save the trained pipeline so it can be reused later.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"\nTrained model saved to: {MODEL_FILE}")

    return model


# ----------------------------- User testing -------------------------------

def predict_message(model, message):
    """Predict whether a user-provided message is spam or ham."""
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    class_names = model.named_steps["classifier"].classes_

    confidence = probabilities[list(class_names).index(prediction)] * 100

    return prediction, confidence


def interactive_testing(model):
    """Allow the user to enter messages until they choose to exit."""
    print("\n" + "=" * 55)
    print("SMS SPAM DETECTOR")
    print("=" * 55)
    print("Enter a message to check whether it is Spam or Ham.")
    print("Type 'exit' to close the program.\n")

    while True:
        message = input("Enter message: ").strip()

        if message.lower() == "exit":
            print("Thank you for using the SMS Spam Detector!")
            break

        if not message:
            print("Please enter a message.\n")
            continue

        prediction, confidence = predict_message(model, message)

        if prediction == "spam":
            print(f"Result: SPAM | Model confidence: {confidence:.2f}%\n")
        else:
            print(f"Result: HAM (Normal Message) | Model confidence: {confidence:.2f}%\n")


# ----------------------------- Main program -------------------------------

def main():
    """Run the complete NLP spam detection workflow."""
    print("=" * 55)
    print("SMS SPAM DETECTION USING NLP")
    print("=" * 55)

    dataset = load_dataset()
    model = train_and_evaluate(dataset)
    interactive_testing(model)


if __name__ == "__main__":
    main()
