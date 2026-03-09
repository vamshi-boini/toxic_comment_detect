import pandas as pd
import numpy as np
import sys
import os

from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

import pickle

# Add parent directory to path to import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocess import clean_text


# Load dataset
df = pd.read_csv("data/train.csv")

# Create single toxicity label
df["label"] = df[
["toxic","severe_toxic","obscene","threat","insult","identity_hate"]
].max(axis=1)

# Clean text
df["comment_text"] = df["comment_text"].apply(clean_text)

# Balance dataset
toxic = df[df.label == 1]
non_toxic = df[df.label == 0]

non_toxic_downsampled = resample(
    non_toxic,
    replace=False,
    n_samples=len(toxic),
    random_state=42
)

df = pd.concat([toxic, non_toxic_downsampled])

print("Dataset size:", len(df))

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    df["comment_text"],
    df["label"],
    test_size=0.2,
    random_state=42
)

# Tokenizer
tokenizer = Tokenizer(num_words=20000, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=200)
X_test_pad = pad_sequences(X_test_seq, maxlen=200)

# Build LSTM model
model = Sequential()

model.add(Embedding(20000,128,input_length=200))

model.add(LSTM(64,return_sequences=False))

model.add(Dropout(0.3))

model.add(Dense(1,activation="sigmoid"))

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# Train model
model.fit(
    X_train_pad,
    y_train,
    epochs=5,
    batch_size=64,
    validation_data=(X_test_pad,y_test)
)

# Save model
model.save("saved_models/lstm_model.h5")

# Save tokenizer - make sure it's saved with full vocabulary
with open("saved_models/tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f)

print("Model Saved Successfully")
print(f"Tokenizer vocabulary size: {len(tokenizer.word_index)}")