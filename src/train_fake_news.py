import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
import re

# Download stopwords (first time only)
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -------------------------------
# Text Cleaning Function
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
# 1. Load Dataset
# -------------------------------

data = pd.read_csv("../data/processed_news.csv")

# Clean content
data['cleaned_content'] = data['content'].apply(clean_text)

# -------------------------------
# 2. Train-Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    data['cleaned_content'],
    data['label'],
    test_size=0.2,
    random_state=42
)

# -------------------------------
# 3. TF-IDF Vectorization
# -------------------------------

vectorizer = TfidfVectorizer(max_features=10000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# 4. Train Model
# -------------------------------

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# -------------------------------
# 5. Evaluation
# -------------------------------

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# 6. Save Model
# -------------------------------

joblib.dump(model, "../models/fake_news_model.pkl")
joblib.dump(vectorizer, "../models/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully.")



