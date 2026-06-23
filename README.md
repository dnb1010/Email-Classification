# Spam Email Classification 📧🚫

An end-to-end Machine Learning and Natural Language Processing (NLP) project designed to classify emails as either **Spam** or **Ham** (Normal). 

## 📝 Project Overview
With the increasing volume of digital communication, filtering out unsolicited and potentially harmful spam emails is crucial. This project leverages the `completeSpamAssassin.csv` dataset to build a robust text classification model using the **Bernoulli Naive Bayes** algorithm. 

## 📊 Dataset Information
* **Source Dataset**: `completeSpamAssassin.csv`
* **Initial Size**: 6,046 email records.
* **Target Variable**: `Label` (1 = Spam, 0 = Ham).
* **Class Distribution**: The dataset has an approximate split of 31.3% Spam and 68.7% Ham emails.

## 🚀 Workflow & Methodology

### 1. Exploratory Data Analysis (EDA)
To understand the underlying patterns and structure of the raw email text, several new features were engineered:
* `no_char`: Total number of characters in the email body.
* `no_words`: Total number of words.
* `no_sent`: Total number of sentences.

**Key Visualizations:**
* **Pie Chart**: Visualizes the distribution of the target variable.
* **Histogram/KDE**: Analyzes the distribution of word counts comparing Spam vs. Ham emails.
* **Correlation Heatmap**: Maps the relationships between numerical features like character count, word count, and sentence count.

### 2. Text Processing Pipeline
Raw email text is inherently unstructured and noisy. The following preprocessing pipeline was applied using the `NLTK` library to clean and standardize the data:
1. **Lowercase Conversion**: Converting all text to lowercase to ensure uniformity.
2. **Tokenization**: Splitting the text sequence into individual words using `word_tokenize`.
3. **Special Character Removal**: Filtering out non-alphanumeric characters.
4. **Stopwords & Punctuation Removal**: Removing common, low-information words (e.g., "the", "is", "and") using NLTK's English stopwords corpus.
5. **Stemming**: Reducing words to their root/base form using the `PorterStemmer` (e.g., "running" becomes "run").

### 3. Feature Extraction
* **TF-IDF Vectorization (Term Frequency-Inverse Document Frequency)**: The `TfidfVectorizer` from Scikit-Learn was used to convert the cleaned, unstructured text into meaningful numerical feature vectors. This technique penalizes overly frequent words and emphasizes rare, informative words.

### 4. Modeling & Evaluation
* **Algorithm**: `BernoulliNB` (Naive Bayes optimized for boolean/binary features).
* **Train/Test Split**: 80% Training Data, 20% Testing Data.
* **Performance Metrics**:
  * **Accuracy**: ~90.65%
  * **Precision**: ~98.65% (A high precision is extremely crucial for spam filters to minimize *false positives*, ensuring legitimate emails are not sent to the spam folder).
  * **Recall**: ~72.88%

### 5. Model Serialization
The trained components were exported for future inference without needing to retrain:
* `vectorizer.pkl`: The fitted TF-IDF Vectorizer.
* `model.pkl`: The trained Bernoulli Naive Bayes classifier.

## 🛠️ Technologies & Libraries Used
* **Language**: Python 3
* **Data Manipulation**: `pandas`, `numpy`
* **Data Visualization**: `matplotlib`, `seaborn`
* **Natural Language Processing**: `nltk`, `string`
* **Machine Learning**: `scikit-learn`
* **Model Serialization**: `joblib`

## 💻 How to Use (Inference)

You can write a simple Python script to load the models and predict new emails:

```python
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string

# 1. Load the saved Vectorizer and Model
vectorizer = joblib.load('vectorizer.pkl')
bnb = joblib.load('model.pkl')

# 2. Define the Text Processing Function
def text_processing(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    text = [i for i in text if i.isalnum()]
    text = [i for i in text if i not in stopwords.words('english') and i not in string.punctuation]
    stemmer = PorterStemmer()
    text = [stemmer.stem(i) for i in text]
    return " ".join(text)

# 3. Prediction Function
def predict_email(text):
    clean_text = text_processing(text)
    vectorized_text = vectorizer.transform([clean_text]).toarray()
    prediction = bnb.predict(vectorized_text)
    return "SPAM" if prediction[0] == 1 else "HAM"

# 4. Test it out!
sample_email = "Congratulations! You win prize!"
print("Result: ", predict_email(sample_email))
```

## 🔮 Future Improvements
* **Advanced NLP Models**: Experiment with Transformer-based models (like BERT or RoBERTa) or Word Embeddings (Word2Vec/GloVe) to capture context better than TF-IDF.
* **Recall Optimization**: Tune the hyperparameters or try algorithms like Support Vector Machines (SVM) or Random Forest to improve the recall score.
* **Lemmatization**: Replace Stemming with Lemmatization (`WordNetLemmatizer`) to extract valid dictionary root words instead of chopped word stems.
