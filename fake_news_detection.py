import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")


# ======================
# 1. Data Loading
# ======================
def load_data(fake_path, true_path):
    # Load fake and real news datasets
    fake_news = pd.read_csv(fake_path)
    real_news = pd.read_csv(true_path)

    # Add labels (1 for fake, 0 for real)
    fake_news["label"] = 1
    real_news["label"] = 0

    # Combine and shuffle
    df = pd.concat([fake_news, real_news], ignore_index=True)
    df = df.sample(frac=1).reset_index(drop=True)

    return df


# ======================
# 2. Text Preprocessing
# ======================
def preprocess_text(text):
    # Lowercase
    text = text.lower()

    # Remove special chars, numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Tokenize
    tokens = text.split()

    # Remove stopwords
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)


# ======================
# 3. Model Training
# ======================
def train_model(X_train, y_train):
    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(stop_words="english", max_df=0.7)
    X_train_tfidf = tfidf.fit_transform(X_train)

    # PassiveAggressiveClassifier
    model = PassiveAggressiveClassifier(max_iter=50)
    model.fit(X_train_tfidf, y_train)

    return model, tfidf


# ======================
# 4. Model Evaluation
# ======================
def evaluate_model(model, tfidf, X_test, y_test):
    X_test_tfidf = tfidf.transform(X_test)
    y_pred = model.predict(X_test_tfidf)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy * 100:.2f}%")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# ======================
# 5. Predict New News
# ======================
def predict_news(model, tfidf, text):
    cleaned_text = preprocess_text(text)
    text_tfidf = tfidf.transform([cleaned_text])
    prediction = model.predict(text_tfidf)
    return "Fake" if prediction[0] == 1 else "Real"


# ======================
# MAIN EXECUTION
# ======================
if __name__ == "__main__":
    # Load dataset (replace paths with your files)
    fake_path = "Fake.csv"  # Replace with your dataset
    true_path = "True.csv"  # Replace with your dataset
    df = load_data(fake_path, true_path)

    # Preprocess text
    df["cleaned_text"] = df["text"].apply(preprocess_text)

    # Split data
    X = df["cleaned_text"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model, tfidf = train_model(X_train, y_train)

    # Evaluate
    evaluate_model(model, tfidf, X_test, y_test)

    # Test prediction
    sample_news = "NASA confirms aliens exist and are living among us."
    print(f"\nSample News: {sample_news}")
    print(f"Prediction: {predict_news(model, tfidf, sample_news)}")
