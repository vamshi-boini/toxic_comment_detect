import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
except ImportError:
    from transformers.models.auto import AutoTokenizer, AutoModelForSequenceClassification

import tensorflow as tf

df = pd.read_csv("data/train.csv")

df['target'] = df[
['toxic','severe_toxic','obscene','threat','insult','identity_hate']
].max(axis=1)

X = df['comment_text']
y = df['target']

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

encodings = tokenizer(
    list(X),
    truncation=True,
    padding=True,
    max_length=128
)

dataset = tf.data.Dataset.from_tensor_slices((
    dict(encodings),
    y
))

train_ds = dataset.batch(16)

from transformers import TFAutoModelForSequenceClassification
model = TFAutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
    loss=model.compute_loss,
    metrics=['accuracy']
)

model.fit(train_ds,epochs=2)

model.save_pretrained("saved_models/bert_model")