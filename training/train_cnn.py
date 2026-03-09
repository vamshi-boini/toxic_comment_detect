import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils.preprocess import load_dataset
from models.cnn_model import build_cnn


# -----------------------------
# 1 Load Dataset
# -----------------------------

print("Loading dataset...")

df = load_dataset("data/train.csv")

X = df["comment_text"]
y = df["target"]


# -----------------------------
# 2 Tokenization
# -----------------------------

print("Tokenizing text...")

vocab_size = 20000
max_len = 200

tokenizer = Tokenizer(num_words=vocab_size)

tokenizer.fit_on_texts(X)

sequences = tokenizer.texts_to_sequences(X)

X = pad_sequences(sequences, maxlen=max_len)


# -----------------------------
# 3 Train Test Split
# -----------------------------

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# 4 Build CNN Model
# -----------------------------

print("Building CNN model...")

model = build_cnn(vocab_size, max_len)

model.summary()


# -----------------------------
# 5 Train Model
# -----------------------------

print("Training CNN model...")

model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=64,
    validation_data=(X_test, y_test)
)


# -----------------------------
# 6 Evaluate Model
# -----------------------------

print("Evaluating model...")

pred = model.predict(X_test)

pred = (pred > 0.5)

print(classification_report(y_test, pred))


# -----------------------------
# 7 Save Model
# -----------------------------

print("Saving model...")

model.save("saved_models/cnn_model.h5")


# -----------------------------
# 8 Save Tokenizer
# -----------------------------

print("Saving tokenizer...")

pickle.dump(
    tokenizer,
    open("saved_models/tokenizer.pkl", "wb")
)


print("CNN Training Completed Successfully!")