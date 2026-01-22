import pickle
from src. data_preprocessing import clean_text

model = pickle.load(open("artifacts/model.pkl", "rb"))
vectorizer = pickle.load(open("artifacts/vectorizer.pkl", "rb"))

pickle.load(open("artifacts/vectorizer.pkl", "rb"))

def predict_spam(text):
    text = clean_text(text)
    vector = vectorizer.transform([text])
    result = model.predict(vector)[0]
    return "spam" if result == 1 else "Not spam"
