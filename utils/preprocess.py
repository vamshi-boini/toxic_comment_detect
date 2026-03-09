import re
import pandas as pd

import re

def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"[^a-zA-Z ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text


def load_dataset(path):

    df = pd.read_csv(path)

    toxicity_columns = [
        'toxic',
        'severe_toxic',
        'obscene',
        'threat',
        'insult',
        'identity_hate'
    ]

    df['target'] = df[toxicity_columns].max(axis=1)

    df['comment_text'] = df['comment_text'].apply(clean_text)

    return df[['comment_text','target']]