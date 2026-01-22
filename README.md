# Spam Detection using NLP

An end-to-end **Spam Detection system** that classifies SMS/Email messsages as **Spam** or **Ham (Not spam)** using **NLP and Machine Learning**.

---

## Project overview
- Real-world SMS spam dataset
- Text preprocessing + **TF-IDF**
- **Multinominal Naive Bayes** classifier
- **~97.7% accuracy**
- API & Docker ready


## Tech stack
- python
- pandas, Numpy
- scikit-learn
- NLTK
- FastAPI
- Docker

---


## project structure
spam-detection-nlp
|__data/
|   |__spam.csv
|   
|__src/
|   |__ __init__.py
|   |__data_preprocessing.py
|   |__train.py
|   |__predict.py
|   
|__artifacts/
|    |__ model.pkl
|    |__ vectorizer.pkl
|   
|__app.py
|__requirements.txt
|__README.md 
|__.gitignore
|__Dockerfile


## MODEL
- TF-IDF (3000 features)
- Multinominal Naive Bayes
- Accuracy: **97.7%**

---

## Run Locally
```bash
pip install -r requirements.txt
python src/train.py
uvicorn app:app --reload

open
http://127.0.0.1:8000/docs


## DOcker
``` bash 
docker build -t spam-detection-nlp .
docker run -p 8000:8000 spam-detection-nlp

open
http://localhost:8000/docs



## Resume Point
Built an NLP-based Spam Detection system using TF-IDF and Multinominal Naive Bayes achieving 97.7% accuracy, with real-world data cleaning and FastAPI deployment readiness.


