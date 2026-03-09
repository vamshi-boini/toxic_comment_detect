# Toxic Comment Detection

A Streamlit‑based web app for binary classification of comments as **toxic** or **non‑toxic**.
The project includes three deep learning models (LSTM, CNN, BERT) trained on
the [Kaggle Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge).

---

## 🧾 Features

- Single and bulk prediction modes
- Model comparison dashboard
- Data‑cleaning utilities (`utils/preprocess.py`)
- Training scripts for each architecture
- Tokenization consistent with training data
- Streamlit front‑end for easy interaction

---

## 🛠️ Setup

1. **Clone repository**

   ```bash
   git clone https://github.com/vamshi-boini/toxic_comment_detect.git
   cd toxic_comment_detect

   # Toxic Comment Detection

A Streamlit‑based web app for binary classification of comments as **toxic** or **non‑toxic**.
The project includes three deep learning models (LSTM, CNN, BERT) trained on
the [Kaggle Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge).

---

## 🧾 Features

- Single and bulk prediction modes
- Model comparison dashboard
- Data‑cleaning utilities (`utils/preprocess.py`)
- Training scripts for each architecture
- Tokenization consistent with training data
- Streamlit front‑end for easy interaction

---

## 🛠️ Setup

1. **Clone repository**

   ```bash
   git clone https://github.com/vamshi-boini/toxic_comment_detect.git
   cd toxic_comment_detect
Create & activate virtual environment

python -m venv .venv
.\.venv\Scripts\Activate.ps1    # Windows PowerShell

Install dependencies
pip install -r requirements.txt

(Optional) Retrain models

LSTM & tokenizer:
python training/train_lstm.py
CNN:
python training/train_cnn.py
BERT:
python training/train_bert.py
Trained weights and tokenizer are saved under saved_models/.

⚠️ Training can take time and requires the dataset data/train.csv.

🚀 Running the App
Visit http://localhost:8501 in your browser.

Pages
Single Prediction – enter text & choose model
Bulk Prediction – upload CSV with comment_text column
Model Comparison – see performance stats
Dataset Insights – word clouds, confusion matrices, etc.
📁 Project Structure
⚙️ Configuration & Notes
Preprocessing: clean_text() is applied both during training and prediction.
Threshold: 0.5 for binary classification (adjustable in app.py).
Tokenizer: stored in saved_models/tokenizer.pkl; retraining regenerates it.
Git ignore: large model files and the virtual environment are excluded.
📌 GitHub Tips
Add any newly trained models to .gitignore or use Git LFS.
Keep data/ out or provide sample files only.
create_models.py only generates dummy structures—not real weights.
🧑‍🤝‍🧑 Contributions
Feel free to open issues or submit pull requests. You can:

improve preprocessing/augmentation
add evaluation scripts
integrate deployment (Heroku, Streamlit Cloud, etc.)
📄 License
This project is open‑source under the MIT License.
Feel free to reuse and modify!

Happy detecting! 💬

