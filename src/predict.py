import joblib
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -------------------------------
# Text Cleaning
# -------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# -------------------------------
# Load Model and Vectorizer
# -------------------------------

model = joblib.load("../models/best_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# -------------------------------
# Take User Input
# -------------------------------

text = input("Enter news text to classify:\n")

cleaned = clean_text(text)
vectorized = vectorizer.transform([cleaned])

prediction = model.predict(vectorized)[0]

proba = None
try:
    proba = model.predict_proba(vectorized)
    print("Prediction Probabilities:", proba)
except:
    print("Model does not support probability output.")


if prediction == 1:
    print("\nPrediction: FAKE NEWS")
else:
    print("\nPrediction: REAL NEWS")
