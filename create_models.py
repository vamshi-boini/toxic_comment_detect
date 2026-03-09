import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils.preprocess import load_dataset
from models.lstm_model import build_lstm
from models.cnn_model import build_cnn

# NOTE: This script creates EMPTY/DUMMY models only for structure testing
# For actual training with real tokenizers, run the training scripts instead:
# - python training/train_lstm.py
# - python training/train_cnn.py
# - python training/train_bert.py

print("="*60)
print("WARNING: This creates DUMMY models only!")
print("Run training scripts instead for real models")
print("="*60)

# Create dummy data for model initialization
dummy_texts = ["This is a sample comment"] * 100
dummy_labels = np.random.randint(0, 2, 100)

# Build and save LSTM model (structure only)
print("\nBuilding LSTM model structure...")
lstm_model = build_lstm(20000, 200)
lstm_model.save("saved_models/lstm_model_dummy.h5")
print("LSTM model saved as: lstm_model_dummy.h5")

# Build and save CNN model (structure only)
print("Building CNN model structure...")
cnn_model = build_cnn(20000, 200)
cnn_model.save("saved_models/cnn_model_dummy.h5")
print("CNN model saved as: cnn_model_dummy.h5")

print("\nNOTE: Real tokenizer and trained models should come from:")
print("  - python training/train_lstm.py  → saved_models/lstm_model.h5")
print("  - python training/train_cnn.py   → saved_models/cnn_model.h5")