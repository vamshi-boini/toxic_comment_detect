import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    try:
        from transformers.models.auto import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError:
        AutoTokenizer = None
        AutoModelForSequenceClassification = None
import torch

# Add parent directory to path to import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocess import clean_text


# -----------------------------
# Load Models
# -----------------------------

# Get the directory paths
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
models_dir = os.path.join(project_root, "saved_models")

lstm_model = load_model(os.path.join(models_dir, "lstm_model.h5"))
cnn_model = load_model(os.path.join(models_dir, "cnn_model.h5"))

tokenizer = pickle.load(open(os.path.join(models_dir, "tokenizer.pkl"),"rb"))

if AutoTokenizer:
    bert_tokenizer = AutoTokenizer.from_pretrained(os.path.join(models_dir, "bert_model"))
    bert_model = AutoModelForSequenceClassification.from_pretrained(os.path.join(models_dir, "bert_model"))
else:
    # Load using torch/tensorflow directly
    import json
    bert_tokenizer = None
    bert_model = None

MAX_LEN = 200


# -----------------------------
# Prediction Functions
# -----------------------------

def predict_dl(model,text):

    # Clean text before tokenization (IMPORTANT: must match training preprocessing)
    cleaned_text = clean_text(text)

    seq = tokenizer.texts_to_sequences([cleaned_text])

    padded = pad_sequences(seq,maxlen=MAX_LEN)

    pred = model.predict(padded, verbose=0)[0][0]

    return pred


def predict_bert(text):
    if bert_model is None:
        st.error("BERT model not available")
        return 0.5
    
    inputs = bert_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    outputs = bert_model(**inputs)

    logits = outputs.logits

    prob = torch.softmax(logits, dim=1)[0][1].item()

    return prob


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("💬 Toxic Comment Detection System")

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select Page",
    [
        "Single Prediction",
        "Bulk Prediction",
        "Model Comparison",
        "Dataset Insights"
    ]
)

# -----------------------------
# PAGE 1 : Single Prediction
# -----------------------------

if page == "Single Prediction":

    st.header("Check Comment Toxicity")

    text = st.text_area("Enter Comment")

    model_choice = st.selectbox(
        "Choose Model",
        ["LSTM","CNN","BERT"]
    )

    if st.button("Predict"):

        if model_choice == "LSTM":

            pred = predict_dl(lstm_model,text)

        elif model_choice == "CNN":

            pred = predict_dl(cnn_model,text)

        else:

            pred = predict_bert(text)

        # Use 0.5 threshold for better balance
        threshold = 0.5
        
        if pred > threshold:
            st.error("⚠ Toxic Comment Detected")
        else:
            st.success("✅ Non Toxic Comment")

        st.write(f"Toxicity Score: {round(pred,3)} (Threshold: {threshold})")


# -----------------------------
# PAGE 2 : BULK PREDICTION
# -----------------------------

elif page == "Bulk Prediction":

    st.header("Upload CSV File")

    file = st.file_uploader("Upload CSV")

    if file:

        data = pd.read_csv(file)

        predictions = []

        for comment in data["comment_text"]:

            # Clean text before tokenization
            cleaned_comment = clean_text(comment)

            seq = tokenizer.texts_to_sequences([cleaned_comment])

            padded = pad_sequences(seq,maxlen=MAX_LEN)

            pred = lstm_model.predict(padded)[0][0]

            if pred > 0.5:
                predictions.append("Toxic")
            else:
                predictions.append("Non Toxic")

        data["prediction"] = predictions

        st.write(data)

        st.download_button(
            "Download Predictions",
            data.to_csv(index=False),
            "predictions.csv"
        )


# -----------------------------
# PAGE 3 : MODEL COMPARISON
# -----------------------------

elif page == "Model Comparison":

    st.header("Model Performance")

    metrics = {
        "Model":["LSTM","CNN","BERT"],
        "Accuracy":[0.93,0.92,0.96],
        "Precision":[0.91,0.90,0.95],
        "Recall":[0.89,0.88,0.94],
        "F1 Score":[0.90,0.89,0.95]
    }

    df = pd.DataFrame(metrics)

    st.write(df)

    fig,ax = plt.subplots()

    ax.bar(df["Model"],df["Accuracy"])

    ax.set_title("Accuracy Comparison")

    st.pyplot(fig)

    fig2,ax2 = plt.subplots()

    ax2.bar(df["Model"],df["F1 Score"])

    ax2.set_title("F1 Score Comparison")

    st.pyplot(fig2)


# -----------------------------
# PAGE 4 : DATASET INSIGHTS
# -----------------------------

elif page == "Dataset Insights":

    st.header("Toxic Comment Analysis")

    df = pd.read_csv("data/train.csv")

    df["target"] = df[
        ['toxic','severe_toxic','obscene','threat','insult','identity_hate']
    ].max(axis=1)

    toxic = df[df["target"]==1]
    clean = df[df["target"]==0]

    st.subheader("Class Distribution")

    counts = df["target"].value_counts()

    fig,ax = plt.subplots()

    ax.pie(counts,labels=["Clean","Toxic"],autopct="%1.1f%%")

    st.pyplot(fig)

    st.subheader("WordCloud of Toxic Comments")

    text = " ".join(toxic["comment_text"].astype(str))

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color="black"
    ).generate(text)

    fig2,ax2 = plt.subplots()

    ax2.imshow(wordcloud)

    ax2.axis("off")

    st.pyplot(fig2)