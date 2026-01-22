import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from data_preprocessing import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("data/spam.csv", header=None, encoding="latin-1")
df = df.iloc[:, :2]
df.columns = ["label", "message"]
print(df.head())
print(df.shape)

df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna(subset=["label"])
print(df["label"].unique())

df['cleaned'] = df['message'].apply(clean_text)

x = df["cleaned"]
y = df["label"]


x_train, x_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=3000)
x_train_vec = vectorizer.fit_transform(x_train)
x_test_vec = vectorizer.transform(x_test)

model = MultinomialNB()
model.fit(x_train_vec, y_train)

y_pred = model.predict(x_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save arifacts
pickle.dump(model, open("artifacts/model.pkl", "wb"))
pickle.dump(vectorizer, open("artifacts/vectorizer.pkl", "wb"))







