import pickle
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from utils.preprocess import clean_text

# Load tokenizer
tokenizer = pickle.load(open('saved_models/tokenizer.pkl','rb'))
print(f'Tokenizer vocab size: {len(tokenizer.word_index)}')

# Test with raw and cleaned text
tests = [
    'this is great',
    'you are terrible',
    'this is amazing',
    'you suck'
]

for test in tests:
    cleaned = clean_text(test)
    seq = tokenizer.texts_to_sequences([cleaned])
    print(f'\nOriginal: "{test}"')
    print(f'Cleaned: "{cleaned}"')
    print(f'Sequence: {seq}')
    print(f'Num tokens found: {len(seq[0]) if seq[0] else 0}')
