"""Train a Fake News classifier (TF-IDF + Logistic Regression).

Dataset: Kaggle "Fake and Real News Dataset" (clmentbisaillon/fake-and-real-news-dataset)
Put Fake.csv and True.csv in the same folder as this file, then run:
    python train.py
"""
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Load data (label: 1 = real, 0 = fake)
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")
fake["label"] = 0
true["label"] = 1
df = pd.concat([fake, true], ignore_index=True)
df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")


# 2. Clean text. Real articles in this dataset often start with
#    "CITY (Reuters) -", which leaks the label, so we remove it.
def clean(text: str) -> str:
    text = re.sub(r"^.{0,60}?\(reuters\)\s*-?\s*", "", text, flags=re.I)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    return re.sub(r"\s+", " ", text).strip()


df["content"] = df["content"].apply(clean)
df = df[df["content"].str.len() > 20].drop_duplicates(subset="content")

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. Vectorize + train
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, ngram_range=(1, 2), max_features=100_000)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(Xtr, y_train)

# 5. Evaluate
pred = model.predict(Xte)
print(classification_report(y_test, pred, target_names=["Fake", "Real"]))
ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["Fake", "Real"]).plot()
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")

# 6. Save
joblib.dump(model, "model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
df["label"].value_counts().rename({0: "Fake", 1: "Real"}).to_csv("class_counts.csv")
print("Saved model.joblib, vectorizer.joblib, confusion_matrix.png, class_counts.csv")
