# TweetSentiment: Real-Time Twitter Sentiment Analysis

## 📌 Project Overview
TweetSentiment is a full-stack real-time web application that predicts the sentiment of tweets or short text inputs. Built with **Flask** and powered by a custom **PyTorch LSTM (Long Short-Term Memory)** deep learning model, the application classifies text into **Positive** or **Negative** sentiments. The project showcases end-to-end machine learning deployment, from raw text preprocessing using NLTK to serving inferences via a REST API and a user-friendly frontend.

---

## ✨ Features
- **Real-Time Inference:** Fast, on-the-fly sentiment prediction using a pre-trained PyTorch LSTM model.
- **Robust NLP Preprocessing:** Custom text cleaning pipeline targeting Twitter data (removes URLs, mentions, hashtags, and special characters; applies NLTK tokenization, stop-word removal, and lemmatization).
- **Responsive Web UI:** Interactive frontend built with HTML, CSS, and JavaScript.
- **RESTful API Endpoint:** The `/predict` endpoint accepts JSON payloads and returns structured sentiment data and class probabilities.
- **Modular Python Code:** Clean architecture separating API routing (`app.py`), model definition/loading (`model_utils.py`), and data processing (`processor.py`).

---

## 📂 Project Structure
```text
.
├── app.py                  # Main Flask application and API routes
├── model_utils.py          # PyTorch model architectures and loading utilities
├── processor.py            # Text preprocessing and Vocabulary class logic
├── requirements.txt        # Python dependencies
├── model/
│   ├── trained_model2.pth  # Saved state_dict of the trained PyTorch LSTM model
│   └── vocab.joblib        # Serialized vocabulary mapping extracted from training
├── static/
│   └── style.css           # Custom CSS styling for the frontend
└── templates/
    └── index.html          # Main HTML structure for the web interface
```

---

## 🛠️ Technologies Used
- **Backend:** Python 3.x, Flask
- **Machine Learning:** PyTorch, torchtext
- **Natural Language Processing (NLP):** NLTK, SpaCy
- **Utilities:** Joblib
- **Frontend:** HTML5, Vanilla CSS, JavaScript (Fetch API)

---

## 🚀 Installation Guide

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/TweetSentiment.git
cd TweetSentiment
```

### 2. Create and activate a Virtual Environment (Optional but recommended)
```bash
python -m venv venv
# On Windows command line:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install required dependencies
```bash
pip install -r requirements.txt
```
*(Note: The application will automatically download required NLTK corpuses such as `punkt`, `stopwords`, and `wordnet` upon first run if they are not already installed).*

---

## 💻 Usage

1. Start the Flask server:
```bash
python app.py
```
2. Open your web browser and navigate to:
```text
http://127.0.0.1:5000/
```
3. Enter a tweet or text snippet in the input area and click the "Predict" button to see the predicted sentiment and class probabilities.

### Interacting via API
You can also send a `POST` request directly to the `/predict` endpoint:
```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "I absolutely love this new update!"}'
```

**Example Response:**
```json
{
  "predicted_class": 1,
  "probabilities": [0.05, 0.95],
  "sentiment": "Positive"
}
```

---

## ⚙️ Configuration
Currently, configuration involves standard Flask environment variables. By default, the application runs in `debug=True` mode on port `5000`. You can edit the `app.run` command in `app.py` or export standard Flask variables (e.g., `FLASK_APP=app.py`, `FLASK_ENV=development`) for your environment.

---

## 📸 Example Output / Screenshots
- **Input Text:** "I am so sad that my favorite show got canceled."
- **Expected Output:**
  - Sentiment: `Negative`
  - Probabilities: Negative ~98%, Positive ~2%

*(Tip: Add a screenshot of the working web application here for visual appeal!)*

---

## 🔮 Future Improvements
- **Multi-Class Sentiment:** Expand the model to predict `Neutral` sentiment.
- **Dockerization:** Add a `Dockerfile` and `docker-compose.yml` for simplified deployment.
- **Production Setup:** Replace the development Flask server with a production-grade WSGI server like Gunicorn/uWSGI running behind Nginx.
- **CI/CD Pipeline:** Integrate GitHub Actions to automate testing and deployment logic.
- **Batch Processing:** Introduce an endpoint to process multiple texts or a CSV file at once.

---

## 📜 License Suggestion
**MIT License**
A short and simple permissive license perfectly suited for an open-source educational or showcase project. It allows commercial use, modification, distribution, and private use.

---

## 🤝 Contribution Guide
Contributions are welcome! If you'd like to improve the app:
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request
