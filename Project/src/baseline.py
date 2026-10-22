import textstat 
import numpy as np
from dataLoader import train, test, data, levels
from collections import Counter
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, confusion_matrix
import seaborn
from seaborn import heatmap
import matplotlib.pyplot as plt

def parallel_data(data):
    t, y, g = [], [], [] 
# parallel arrays holding the full text not split into paragraphs t
# the reading level y
# the text ID or group g
    for text_ID, versions in data.items():
        for level in levels:
            full_text = " ".join(data[text_ID][level])
            t.append(full_text)
            y.append(level)
            g.append(text_ID)
    return t, y, g

t_train, y_train, g_train = parallel_data(train)
t_test, y_test, g_test = parallel_data(test)
t_all, y_all, g_all = parallel_data(data)

score_train = [textstat.flesch_reading_ease(text) for text in t_train]
score_train, y_train, g_train = np.array(score_train), np.array(y_train), np.array(g_train)

score_test = [textstat.flesch_reading_ease(text) for text in t_test]
score_test, y_test, g_test = np.array(score_test), np.array(y_test), np.array(g_test)

score_all = [textstat.flesch_reading_ease(text) for text in t_all]
score_all, y_all, g_all = np.array(score_all), np.array(y_all), np.array(g_all)

print(len(t_train), len(y_train), len(g_train)) # check that all lists have the same length
print(set(Counter(g_train).values())) # check that every text_ID appears three times once for each level for all texts
print(score_train[:12])
print(y_train[:12])
print(g_train[:12])

# function that will be used for the prediction, it takes two thresholds
# With the FRE lower score means more difficult
# anything below t_low is advanced, anything equal or above t_low is intermediate until it is higher than t_high,
# which makes it elementary.
gkf = GroupKFold(n_splits = 5)

#for i, (train_index, valid_index) in enumerate(gkf.split(score, y, g)):
    #print(f"Fold {i}:")
    #print(f"Train: index={train_index}, group={g[train_index]}")
    #print(f"Validation:  index={valid_index}, group={g[valid_index]}")

folds = list(gkf.split(score_train, y_train, g_train)) # saving the folds so I can use them later in my other models with the same splits

# I am defining the thresholds myself based on the FRE documentation
# The documentation reports seven classes in total.
# I count "Very Easy" plus "Easy" as Elementary,
# "Fairly Easy", "medium" and "Fairly Difficult" as Intermediate and
# "Difficult" and "Very difficult" as Advanced.
th_low = 50
th_high = 79   

def baseline_predict(low, high, scores): 
    predictions = []
    for s in scores:
        if s > high:
            p = "Elementary"
        elif s < low:
            p = "Advanced"
        else:
            p = "Intermediate"
        predictions.append(p)
    return predictions

def baseline_eval(pred_labels, gold_labels):
    counter = 0
    comp = zip(pred_labels, gold_labels)
    for c in comp:
        if c[0] == c[1]:
            counter += 1
    accuracy = counter / len(pred_labels)
    macro_f1 = f1_score(gold_labels, pred_labels, average="macro")
    cm = confusion_matrix(gold_labels, pred_labels, labels=(levels))

    return accuracy, macro_f1, cm

def display_cm(cm, title, filename, normalize=False):
    if normalize:
        cm=cm/cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
    else:
        fmt = "d"
    plt.figure(figsize=(6,5))
    seaborn.heatmap(cm, annot=True, fmt=fmt, cmap="Blues", xticklabels=levels, yticklabels=levels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()

acc_all, f1_all, cm_all = baseline_eval(baseline_predict(th_low, th_high, score_all), y_all)
acc_test, f1_test, cm_test = baseline_eval(baseline_predict(th_low, th_high, score_test), y_test)

print(f"Accuracy for the whole data: {acc_all}.\n f1 marco for the whole data: {f1_all}.")
display_cm(cm_all, "Confusion matrix: whole data.", "Project/plots/CM_Base_allData.png")

print(f"Accuracy for the test data: {acc_test}.\n f1 marco for the test data: {f1_test}.")
display_cm(cm_test, "Confusion matrix: test data.", "Project/plots/CM_Base_testData.png")
