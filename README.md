# 🔍 Fake Profile Detection — ML & Deep Learning

> Detect fake/bot Instagram profiles using an ensemble of Random Forest, SVM, and LSTM models.  
> Bachelor's Major Project | Python · TensorFlow · Scikit-learn · Flask

---

## 📌 Overview

This project builds a machine learning system to classify Instagram profiles as **real or fake** by analyzing behavioral and statistical features. Three models are trained and combined via majority vote for the final prediction.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** | **91.67%** | **93.10%** | **90.00%** | **91.53%** |
| SVM | 88.33% | 91.07% | 85.00% | 87.93% |
| LSTM (RNN) | 87.50% | 90.91% | 83.33% | 86.96% |

> Trained on 696 Instagram profiles (576 train / 120 test). Best model: Random Forest with 91.67% accuracy and 93.10% precision.

---

## 🏗️ Architecture

```
data/train.csv ──► preprocess.py ──► SMOTE + Scaling
                                          │
                     ┌────────────────────┼────────────────────┐
                     ▼                    ▼                    ▼
              Random Forest              SVM                 LSTM
                     │                    │                    │
                     └────────────────────┴────────────────────┘
                                    Majority Vote
                                          │
                                   Flask REST API
                                          │
                                     Web UI (/)
```

---

## 📁 Project Structure

```
fake-profile-detection/
├── data/                   # Place train.csv and test.csv here
├── src/
│   ├── preprocess.py       # Data loading, SMOTE, scaling
│   ├── train.py            # Train all 3 models + save metrics
│   ├── evaluate.py         # ROC curves, re-evaluation
│   └── predict.py          # Inference helper (used by Flask)
├── app/
│   ├── app.py              # Flask API server
│   └── templates/
│       └── index.html      # Web UI
├── models/                 # Saved .pkl and .keras files (generated)
├── reports/                # Confusion matrices, ROC curve (generated)
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/AdithyaRao18/fake-profile-detection.git
cd fake-profile-detection
```

### 2. Create virtual environment (requires Python 3.11)
```bash
py -3.11 -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
Download from Kaggle: [Instagram Fake and Real Profiles](https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts)  
Place `train.csv` and `test.csv` inside the `data/` folder.

### 5. Train models
```bash
python src/train.py
```
This saves models to `models/` and prints a comparison table.

### 6. Start Flask app
```bash
python app/app.py
```
Open **http://localhost:5000** in your browser.

---

## 🐳 Docker

```bash
# Build
docker build -t fake-profile-detector .

# Run (mount your data folder)
docker run -p 5000:5000 -v %cd%/data:/app/data fake-profile-detector
```

---

## 🧪 Features Used

| Feature | Description |
|---|---|
| `profile pic` | Whether profile has a photo (1/0) |
| `nums/length username` | Ratio of digits in username |
| `fullname words` | Word count in display name |
| `nums/length fullname` | Ratio of digits in full name |
| `name==username` | Whether name equals username (1/0) |
| `description length` | Bio character count |
| `external URL` | Has a link in bio (1/0) |
| `private` | Private account (1/0) |
| `#posts` | Number of posts |
| `#followers` | Follower count |
| `#follows` | Following count |

---

## 🛠️ Tech Stack

`Python` · `TensorFlow / Keras` · `Scikit-learn` · `imbalanced-learn (SMOTE)` · `Flask` · `Pandas` · `NumPy` · `Matplotlib`

---

## 👤 Author

**Adithya Surineni**  
[LinkedIn](https://linkedin.com/in/adithya-s-129a253b6) · [Portfolio](https://adithya18edu.vercel.app) · [GitHub](https://github.com/AdithyaRao18)
