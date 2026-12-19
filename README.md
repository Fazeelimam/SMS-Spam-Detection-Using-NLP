# SMS Spam Detection Using NLP and Naive Bayes

## 1. Project overview

This beginner-friendly Natural Language Processing (NLP) project classifies SMS text messages into two categories:

- **Spam:** unwanted, suspicious, or promotional messages.
- **Ham:** normal, legitimate messages.

The project uses Python, NLTK, TF-IDF, and a Multinomial Naive Bayes classifier.

## 2. Dataset

The project uses the **SMS Spam Collection** dataset from the UCI Machine Learning Repository.

- Dataset page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- The dataset contains SMS messages labelled as `ham` or `spam`.
- The program automatically downloads and extracts the dataset on its first run.
- An internet connection is required for the first run and for downloading NLTK language resources.

## 3. Requirements

- Python 3.9 or newer
- Internet connection for the first run
- The Python packages listed in `requirements.txt`

## 4. Run the project on Windows

Open Command Prompt in this project folder and run:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python spam_detector.py
```

If `python` does not work, try `py` instead:

```bash
py -m venv venv
venv\Scripts\activate
py -m pip install -r requirements.txt
py spam_detector.py
```

## 5. Run the project on Google Colab

1. Open https://colab.research.google.com/
2. Upload `spam_detector.py` and `requirements.txt`, or upload the project ZIP and extract it.
3. Install packages in a notebook cell:

```python
!pip install pandas nltk scikit-learn joblib
```

4. Run the script:

```python
!python spam_detector.py
```

The first run downloads the dataset and NLTK resources. Colab needs internet access.

## 6. NLP techniques used

1. **Lowercasing:** makes words consistent, for example `FREE` becomes `free`.
2. **Tokenization:** splits a message into individual words.
3. **Stopword removal:** removes common English words such as `the`, `is`, and `a`.
4. **Lemmatization:** reduces words to dictionary base forms.
5. **Stemming:** reduces words to word stems.
6. **TF-IDF:** represents text as numerical features based on word importance.
7. **Naive Bayes classification:** learns patterns from labelled messages and predicts the class of new messages.

For a simple classroom implementation, lemmatization is applied before stemming. This is a demonstration of both preprocessing techniques; it is not the only possible preprocessing order.

## 7. How the program works

1. Download and load the SMS dataset.
2. Separate messages (`X`) from labels (`y`).
3. Split the data into 80% training and 20% testing.
4. Preprocess the text and convert it to TF-IDF features.
5. Train a Multinomial Naive Bayes classifier.
6. Evaluate the model with accuracy, precision, recall, F1-score, and a confusion matrix.
7. Ask the user to enter a message and display the prediction.

## 8. Example messages to test

**Example A**

```text
Congratulations! You have won a free prize. Click here to claim now.
```

Expected type: likely Spam.

**Example B**

```text
Hi, are you coming to university tomorrow?
```

Expected type: likely Ham.

**Example C**

```text
URGENT! You have won a cash reward. Call now to claim.
```

Expected type: likely Spam.

Predictions are made by the trained model. They are not guaranteed for every message.

## 9. Important notes

- The displayed accuracy is calculated from the test split; do not write a made-up accuracy in the report or presentation.
- Save screenshots of your own program output after running it.
- Both group members should understand the preprocessing, TF-IDF, train/test split, and Naive Bayes classifier.
- Add both students' names and roll numbers to the project and presentation before submission.

## 10. References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: New collection and results. *Proceedings of the 2011 ACM Symposium on Document Engineering*. https://doi.org/10.1145/2034691.2034742
2. UCI Machine Learning Repository. SMS Spam Collection. https://archive.ics.uci.edu/dataset/228/sms+spam+collection
3. NLTK Documentation. https://www.nltk.org/
4. scikit-learn Documentation. https://scikit-learn.org/stable/
