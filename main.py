import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("tickets.csv")

print("Dataset:")
print(df.head())

# Input and output
X = df["ticket"]
y = df["category"]

# Convert text into numbers
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# Test custom input
sample = ["Payment issue in my account"]

sample_vector = vectorizer.transform(sample)

prediction = model.predict(sample_vector)

print("\nPredicted Category:", prediction[0])

# Priority prediction
def get_priority(text):
    high_words = ["failed", "error", "urgent", "not working"]

    for word in high_words:
        if word in text.lower():
            return "High"

    return "Medium"

ticket = "Internet not working"

print("\nPriority:", get_priority(ticket))