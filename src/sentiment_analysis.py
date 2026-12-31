import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


def load_sentiment_data(file_path):
    """
    Load labeled financial sentences from Financial PhraseBank.
    """

    data = []

    with open(file_path, "r", encoding="latin-1") as file:
        for line in file:
            line = line.strip()

            if "@" in line:
                sentence, sentiment = line.rsplit("@", 1)

                data.append({
                    "Sentence": sentence,
                    "Sentiment": sentiment
                })

    return pd.DataFrame(data)


def train_sentiment_model(df):
    """
    Train a financial news sentiment classification model.
    """

    X = df["Sentence"]
    y = df["Sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n===== Sentiment Model Evaluation =====")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    return model


def predict_sentiment(model, sentence):
    """
    Predict sentiment of a financial news sentence.
    """

    prediction = model.predict([sentence])[0]

    return prediction


if __name__ == "__main__":

    file_path = "data/FinancialPhraseBank/Sentences_50Agree.txt"

    df = load_sentiment_data(file_path)

    print("Dataset loaded successfully.")
    print("Total sentences:", len(df))
    print("\nSentiment Distribution:")
    print(df["Sentiment"].value_counts())

    model = train_sentiment_model(df)

    test_sentence = "The company reported strong revenue growth and higher profits."

    sentiment = predict_sentiment(model, test_sentence)

    print("\n===== Financial News Sentiment =====")
    print("News:", test_sentence)
    print("Predicted Sentiment:", sentiment)