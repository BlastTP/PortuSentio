import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import classification_report
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


class WeightedTrainer(Trainer):
    def __init__(self, *args, weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.weights)
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss



class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        item = self.tokenizer(self.texts[idx], truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return {key: val.squeeze(0) for key, val in item.items()}


def preprocess_data(file_path):
    df = pd.read_csv(file_path, low_memory=False)
    df = df.dropna(subset=['review_text', 'overall_rating'])

    df['label'] = df['overall_rating'].apply(lambda x: 2 if x >= 4 else 0 if x <= 2 else 1)  # 2 = pozytywne, 1 = neutralne, 0 = negatywne
    df['label'] = df['label'].astype(int)
    return df


def load_model_and_tokenizer():
    tokenizer = BertTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")
    model = BertForSequenceClassification.from_pretrained("neuralmind/bert-base-portuguese-cased", num_labels=3)
    return tokenizer, model

def train_model(df, tokenizer, model, device):
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['review_text'].tolist(), df['label'].tolist(), test_size=0.2, random_state=42, stratify=df['label'])

    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer)

    class_weights = compute_class_weight(class_weight='balanced',
                                         classes=np.unique(df['label']),
                                         y=df['label'])
    weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=2,          
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,           
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1
    )


    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        weights=weights, 
    )

    model.to(device)
    trainer.train()

    model.save_pretrained('./sentiment_model')
    tokenizer.save_pretrained('./sentiment_model')

    return trainer, val_dataset


def predict_comment(model, tokenizer, device, comment):
    model.eval()
    encoded_comment = tokenizer(comment, truncation=True, padding=True, max_length=128, return_tensors="pt")
    encoded_comment = {key: val.to(device) for key, val in encoded_comment.items()}

    with torch.no_grad():
        outputs = model(input_ids=encoded_comment['input_ids'], attention_mask=encoded_comment['attention_mask'])
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()

    return "Positivo" if prediction == 2 else "Neutro" if prediction == 1 else "Negativo"


def load_saved_model():
    tokenizer = BertTokenizer.from_pretrained('sentiment_model')
    model = BertForSequenceClassification.from_pretrained('sentiment_model', num_labels=3)
    return tokenizer, model


def save_model(model, tokenizer, model_path="sentiment_model", tokenizer_path="sentiment_tokenizer"):
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(tokenizer_path)


if __name__ == "__main__":
    file_path = 'B2W-Reviews01.csv'
    df = preprocess_data(file_path)
    tokenizer, model = load_model_and_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trainer, val_dataset = train_model(df, tokenizer, model, device)
    save_model(model, tokenizer)

    predictions = trainer.predict(val_dataset)
    preds = torch.argmax(torch.tensor(predictions.predictions), dim=1).tolist()

    true_labels = [val_dataset[i]['labels'].item() for i in range(len(val_dataset))]
    print(classification_report(true_labels, preds))
