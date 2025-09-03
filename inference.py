import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 📚 Download NLTK resources (if not already)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# 🔁 Load saved model and vectorizer
model = joblib.load('model/sentiment_model.pkl')
vectorizer = joblib.load('model/tfidf_vectorizer.pkl')

# 🧹 Preprocessing function
def preprocess_review(review_text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    review = re.sub('[^a-zA-Z]', ' ', review_text)
    review = review.lower().split()
    review = [lemmatizer.lemmatize(word) for word in review if word not in stop_words]
    return ' '.join(review)

# 🔮 Prediction function
def predict_sentiment(review_text):
    cleaned = preprocess_review(review_text)
    vectorized = vectorizer.transform([cleaned]).toarray()
    prediction = model.predict(vectorized)[0]
    return "Positive 😊" if prediction == 1 else "Negative 😞"

# 🧪 Example usage
if __name__ == "__main__":
    sample = input("Enter a restaurant review: ")
    result = predict_sentiment(sample)
    print("Predicted Sentiment:", result)