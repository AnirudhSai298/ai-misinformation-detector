import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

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
# Load Dataset
# -------------------------------

data = pd.read_csv("../data/processed_news.csv")
data['cleaned_content'] = data['content'].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    data['cleaned_content'],
    data['label'],
    test_size=0.2,
    random_state=42
)

# -------------------------------
# TF-IDF
# -------------------------------

vectorizer = TfidfVectorizer(max_features=10000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# Models
# -------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append([name, accuracy, precision, recall, f1])

# -------------------------------
# Display Results
# -------------------------------

results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
)

print("\n=== Model Comparison Results ===")
print(results_df)

# -------------------------------
# Select Best Model
# -------------------------------

best_model_name = results_df.sort_values(by="F1 Score", ascending=False).iloc[0]["Model"]

print(f"\nBest Model Based on F1 Score: {best_model_name}")

best_model = models[best_model_name]

# Save best model
import joblib
joblib.dump(best_model, "../models/best_model.pkl")
joblib.dump(vectorizer, "../models/vectorizer.pkl")

print("Best model and vectorizer saved successfully.")
