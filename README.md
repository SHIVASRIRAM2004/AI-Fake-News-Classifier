# 📰 AI-Powered Social Media Fake News Classifier

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-green.svg)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

> An AI-powered fake news detection system that uses an ensemble of XGBoost, SVM, and LSTM models to classify social media posts and news articles as real or fake.

---

## 🔍 About the Project

With the rapid spread of misinformation on social media, detecting fake news has become critical. This system leverages multiple machine learning and deep learning models to analyze textual content and predict whether a news article or social media post is fake or real — with high confidence through ensemble learning.

---

## ✨ Features

- 🌲 **XGBoost** — Gradient boosting classifier with TF-IDF features
- 🧠 **SVM** — Support Vector Machine with probability estimation
- 🔁 **LSTM** — Deep learning model for sequential text understanding
- 🔗 **Ensemble Learning** — Weighted combination (XGBoost 30% + SVM 30% + LSTM 40%)
- 📊 Model-wise prediction probabilities displayed
- 🚨 Final verdict: FAKE or REAL with confidence score
- 🌐 Deployed via Streamlit for real-time predictions

---

## 🛠️ Tech Stack

| Technology | Usage |
|------------|-------|
| Python | Core programming language |
| Streamlit | Web application framework |
| TensorFlow / Keras | LSTM deep learning model |
| Scikit-learn | SVM model |
| XGBoost | Gradient boosting model |
| TF-IDF | Text feature extraction |
| Pandas / NumPy | Data processing |
| Pickle | Model serialization |

---

## 📁 Project Structure

```
AI-Fake-News-Classifier/
│
├── app.py                    # Main Streamlit web application
│
├── src/
│   └── preprocess.py         # Text cleaning and preprocessing
│
├── models/
│   ├── tfidf.pkl             # Trained TF-IDF vectorizer
│   ├── xgb_model.pkl         # Trained XGBoost model
│   ├── svm_model.pkl         # Trained SVM model
│   ├── tokenizer.pkl         # Keras tokenizer
│   └── lstm_model.h5         # Trained LSTM model
│
├── data/                     # Training datasets
├── requirements.txt          # Python dependencies
└── README.md
```

---

## ⚙️ How to Run Locally

**Step 1: Clone the repository**
```bash
git clone https://github.com/SHIVASRIRAM2004/AI-Fake-News-Classifier.git
cd AI-Fake-News-Classifier
```

**Step 2: Install dependencies**
```bash
pip install -r requirements.txt
```

**Step 3: Run the app**
```bash
streamlit run app.py
```

**Step 4: Open in browser**
```
http://localhost:8501
```

---

## 🧠 How It Works

1. User pastes a news article or social media post
2. Text is cleaned and preprocessed
3. Three models independently predict fake probability:
   - XGBoost uses TF-IDF vectorized features
   - SVM uses TF-IDF vectorized features
   - LSTM uses tokenized padded sequences
4. Ensemble combines predictions with weighted average
5. Final verdict displayed with confidence score

---

## 📊 Ensemble Logic

```python
ensemble_prob = (0.3 × XGBoost) + (0.3 × SVM) + (0.4 × LSTM)

if ensemble_prob >= 65%:
    → 🚨 FAKE NEWS
else:
    → ✅ REAL NEWS
```

---

## 👨‍💻 Author

**S. Shiva Prasad**
- GitHub: [@SHIVASRIRAM2004](https://github.com/SHIVASRIRAM2004)
- LinkedIn: [linkedin.com/in/shivaaa2004](https://linkedin.com/in/shivaaa2004)

---

## 📄 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgements

- Datasets sourced from Kaggle and public fake news repositories

