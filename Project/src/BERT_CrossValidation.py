
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
from dataLoader import train
from LogReg_CrossValidation import train_folds
from helper import save_results

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
level_to_num = {"Elementary": 0, "Intermediate": 1, "Advanced": 2}

rows = []
for id, texts in train.items():
    for label, text in texts.items():
        rows.append({"text_id": id, "label": level_to_num[label], "text": " ".join(text)})
df = pd.DataFrame(rows)

hyperparameters = {
    "model" : 'bert-base-uncased',
    "num_classes" : 3,
    "max_length" : 128,
    "batch_size" : 16,
    "num_epochs" : 4,
    "learning_rate" : 2e-5}

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels
    
    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoding = tokenizer(text, padding='max_length', truncation=True, max_length=hyperparameters["max_length"], return_tensors='pt')
        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': torch.tensor(label)}

def evaluate(model, loader):
    model.eval()
    val_pred, golds, batch_loss = [], [], []
    with torch.no_grad():
        for batch in loader:
            outputs = model(input_ids=batch['input_ids'].to(device), 
                            attention_mask=batch['attention_mask'].to(device),
                            labels=batch['labels'].to(device))
            batch_loss.append(outputs.loss.item())
            val_pred.extend(outputs.logits.argmax(dim=1).tolist())
            golds.extend(batch['labels'].tolist())
    model.train()
    return accuracy_score(golds, val_pred), sum(batch_loss)/len(batch_loss), f1_score(golds, val_pred, average="macro")

def CrossValid(hyperparameters,tr,va):
        torch.manual_seed(42)
        train_loader = DataLoader(TextDataset(tr["text"].tolist(), tr["label"].tolist()), batch_size=hyperparameters["batch_size"], shuffle=True)
        val_loader = DataLoader(TextDataset(va["text"].tolist(), va["label"].tolist()), batch_size=hyperparameters["batch_size"], shuffle=False)

        model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=hyperparameters["learning_rate"])
        accuracies, f1_scores, val_losses, train_losses = [], [], [], []
        model.train()
        for epoch in range(hyperparameters["num_epochs"]):
            loss_per_epoch =[]
            for batch in train_loader:
                optimizer.zero_grad()
                outputs = model(input_ids=batch['input_ids'].to(device), 
                                attention_mask=batch['attention_mask'].to(device),                             
                                labels=batch['labels'].to(device))
                loss = outputs.loss
                loss_per_epoch.append(loss.item())
                loss.backward()
                optimizer.step()
            train_losses.append(sum(loss_per_epoch)/len(loss_per_epoch))
            a, v, f = (evaluate(model, val_loader))
            f1_scores.append(f)
            accuracies.append(a)
            val_losses.append(v)
        del model, optimizer
        torch.cuda.empty_cache()
        return accuracies, val_losses, train_losses, f1_scores

if __name__ == "__main__":
    experiment_hp = [{"learning_rate":lr, "batch_size": bs, "num_epochs": 6} for lr in [5e-5, 6e-5] for bs in [16,32]]

    exp_results = []
    for exp in experiment_hp:
        fold_acc, fold_val_loss, fold_train_loss, fold_f1 = [], [], [], []
        for train_ids, valid_ids in train_folds:
            tr = df[df["text_id"].isin(train_ids)]
            va = df[df["text_id"].isin(valid_ids)]
            a, vl, tl, f = CrossValid(exp, tr, va)
            fold_acc.append(a)
            fold_val_loss.append(vl)
            fold_train_loss.append(tl)
            fold_f1.append(f)

        exp_acc = np.array(fold_acc)
        exp_val_loss = np.array(fold_val_loss)
        exp_train_loss = np.array(fold_train_loss)
        exp_f1 = np.array(fold_f1)
        for epoch in range (exp["num_epochs"]):
            exp_results.append({"lr": exp["learning_rate"], "bs": exp["batch_size"], "epoch": epoch+1, 
                                "mean acc": exp_acc[:, epoch].mean(), "mean valid loss": exp_val_loss[:, epoch].mean(), 
                                "mean train loss": exp_train_loss[:, epoch].mean(), "std acc": exp_acc[:, epoch].std(), 
                                "mean macro f1": exp_f1[:, epoch].mean(), "std macro f1": exp_f1[:, epoch].std()})
        save_results("BERT", "CrossValid-3", exp_results)
    df_results = pd.DataFrame(exp_results).sort_values("mean acc", ascending=False)

    print(df_results.head(10))
