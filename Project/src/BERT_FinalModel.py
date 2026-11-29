import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import BertForSequenceClassification
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
import pandas as pd
from dataLoader import train, test
from helper import save_results
from baseline import display_cm
from pathlib import Path
from BERT_CrossValidation import TextDataset

models_dir = Path(__file__).resolve().parent.parent / "models"
plots_dir = Path(__file__).resolve().parent.parent / "plots"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
level_to_num = {"Elementary": 0, "Intermediate": 1, "Advanced": 2}

def get_DataFrame(split):
    rows = []
    for id, texts in split.items():
        for label, text in texts.items():
            rows.append({"text_id": id, "label": level_to_num[label], "text": " ".join(text)})
    return pd.DataFrame(rows)

hyperparameters = {
    "model" : 'bert-base-uncased',
    "num_classes" : 3,
    "max_length" : 128,
    "batch_size" : 16,
    "num_epochs" : 3,
    "learning_rate" : 5e-5}

def TransformerTrain(hyperparameters,tr):
        torch.manual_seed(42)
        loader = DataLoader(TextDataset(tr["text"].tolist(), tr["label"].tolist()), 
                            batch_size=hyperparameters["batch_size"], shuffle=True)
        model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=hyperparameters["learning_rate"])
        train_losses = []
        model.train()
        for epoch in range(hyperparameters["num_epochs"]):
            losses =[]
            for batch in loader:
                optimizer.zero_grad()
                outputs = model(input_ids=batch['input_ids'].to(device), 
                                attention_mask=batch['attention_mask'].to(device),                             
                                labels=batch['labels'].to(device))
                loss = outputs.loss
                losses.append(loss.item())
                loss.backward()
                optimizer.step()
            train_losses.append(sum(losses)/len(losses))
        return model, train_losses

def TransformerPredict(model, data):
    loader = DataLoader(TextDataset(data["text"].tolist(), data["label"].tolist()), 
                         batch_size=hyperparameters["batch_size"], shuffle=False)
    model.eval()
    predictions, golds = [],[]
    with torch.no_grad():
        for batch in loader:
            logits = model(input_ids=batch['input_ids'].to(device), 
                                attention_mask=batch['attention_mask'].to(device)).logits
            predictions.extend(logits.argmax(dim=1).tolist())
            golds.extend(batch["labels"].tolist())
    return predictions, golds

if __name__ == "__main__":
    train_all, test_df = get_DataFrame(train), get_DataFrame(test)
    model, train_losses = TransformerTrain(hyperparameters, train_all)
    model.save_pretrained(models_dir/"BERT_final-3")
    predictions, golds = TransformerPredict(model, test_df)
    cm = confusion_matrix(golds, predictions, labels=[0,1,2])
    display_cm(cm, title="bert-3", filename=plots_dir / f"confusion_matrix_BERT-3.png")
    save_results("BERT_base_uncased-3", "Test", [{"accuracy": accuracy_score(golds, predictions), "Macro-F1": f1_score(golds, predictions, average="macro"),
                                                "train_loss_epoch": train_losses}])
    print(classification_report(golds, predictions, target_names=["Elementary", "Intermediate", "Advanced"], digits=3, zero_division=0))
