**Restaurant Review Sentiment Analysis**
This project is a sentiment analysis model that predicts whether a restaurant review is positive or negative. It includes a script to train the model and another for making predictions on new data.

**Files**
train.py: This script is used to train the sentiment analysis model. It takes the Restaurant_Reviews.tsv dataset, preprocesses the text, and trains a classifier. The trained model (sentiment_model.pkl) and the TF-IDF vectorizer (tfidf_vectorizer.pkl) are saved to the model/ directory.

inference.py: This script demonstrates how to use the pre-trained model to predict the sentiment of a new review provided by the user.

Restaurant_Reviews.tsv: This is a tab-separated value (TSV) file containing the dataset of restaurant reviews used for training and evaluation. It has two columns: Review (the text) and Liked (a binary label: 1 for positive, 0 for negative).

model/: This directory contains the saved machine learning model and vectorizer files.

**How to Use**
1. Training the Model
Before you can make predictions, you need to train the model and save it to the model/ directory.

Clone the repository:

**Bash**
git clone https://github.com/vishnuvardhan939/RestaurantReview.git
cd RestaurantReview
Install dependencies:
The project requires the following Python libraries. You can install them using pip:

**Bash**

pip install joblib nltk pandas scikit-learn
Run the training script:

**Bash**

python train.py
This will create the model folder and save the sentiment_model.pkl and tfidf_vectorizer.pkl files inside it.

2. Making Predictions
Once the model has been trained, you can use the inference.py script.

Run the inference script:

**Bash**

python inference.py
The script will prompt you to "Enter a restaurant review:". Type a review and press Enter. The script will then output the predicted sentiment.

**Dependencies**
Python 3.x

scikit-learn: For machine learning models and TF-IDF vectorization.

pandas: For data manipulation.

joblib: For saving and loading the model and vectorizer.

