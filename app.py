from fastapi import FastAPI
from src.predict import predict_spam

app = FastAPI()

@app.get("/")
def home():
    return {"message": "spam Detection API"}

@app.post("/predict")
def predict (message: str):
    result = predict_spam(message)
    return {"prediction": result}
