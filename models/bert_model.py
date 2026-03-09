from transformers import BertTokenizer
from transformers import TFBertForSequenceClassification

def load_bert():

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased"
    )

    model = TFBertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=2
    )

    return tokenizer,model