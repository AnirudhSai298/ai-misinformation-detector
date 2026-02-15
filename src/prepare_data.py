import pandas as pd

# Load datasets
fake = pd.read_csv("../data/Fake.csv")
true = pd.read_csv("../data/True.csv")

# Add labels
fake["label"] = 1   # Fake news
true["label"] = 0   # Real news

# Combine datasets
data = pd.concat([fake, true], ignore_index=True)

# Combine title + text
data["content"] = data["title"] + " " + data["text"]

# Keep only necessary columns
data = data[["content", "label"]]

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Save processed dataset
data.to_csv("../data/processed_news.csv", index=False)

print("Dataset prepared successfully.")
print(data.head())
