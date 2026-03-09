from transformers import BertTokenizer, BertForSequenceClassification
import os

# Create BERT model directory
os.makedirs("saved_models/bert_model", exist_ok=True)

print("Creating BERT tokenizer and model...")

# Create and save BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
tokenizer.save_pretrained("saved_models/bert_model")

# Create and save BERT model
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
model.save_pretrained("saved_models/bert_model")

print("BERT model and tokenizer saved successfully!")