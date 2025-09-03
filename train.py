import os
import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# 📁 Create model directory if it doesn't exist
os.makedirs("model", exist_ok=True)

# 📚 Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# 🔍 Load dataset
dataset = pd.read_csv('Restaurant_Reviews.tsv', delimiter='\t')

# 🧹 Text preprocessing with lemmatization
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
corpus = []

for i in range(len(dataset)):
    review = re.sub('[^a-zA-Z]', ' ', dataset['Review'][i])
    review = review.lower().split()
    review = [lemmatizer.lemmatize(word) for word in review if word not in stop_words]
    corpus.append(' '.join(review))

# 🔠 Feature extraction using TF-IDF
tfidf = TfidfVectorizer(max_features=1500)
X = tfidf.fit_transform(corpus).toarray()
y = dataset.iloc[:, 1].values

# 🔀 Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 🧠 Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# 📊 Evaluate model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {acc * 100:.2f}%")
print("Confusion Matrix:\n", cm)

# 💾 Save model and vectorizer
joblib.dump(model, 'model/sentiment_model.pkl')
joblib.dump(tfidf, 'model/tfidf_vectorizer.pkl')