import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import KFold

results_dir = Path(__file__).resolve().parent.parent / "results"
levels = ["Elementary", "Intermediate", "Advanced"] # name of the levels are the columns in each file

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

def turn_json(obj):
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
        return obj
    elif isinstance(obj, np.generic):
        obj = obj.item()
        return obj 
    raise TypeError(f"Cannot serialize object of type {type(obj).__name__}")
       
def save_results(model, split, metrics, params=None, levels=None):
    results = {"model": model, "split": split, "metrics": metrics, "params": params, "label_order": levels}
    results_dir.mkdir(parents=True, exist_ok=True)

    json_results = json.dumps(results, indent=4, default=turn_json)
    with open(results_dir / f"{model}_{split}.json", "w") as file:
        file.write(json_results)

# I want a function that will create the folds once so I can reause it for both models
# That way they get the same texts in the same splits for the cross validation 
def make_folds(groups, n_splits=5, seed=42):
    ids = np.unique(groups) # filtering so its only one group number not 3, otherwise I would split the groups apart
    splitting = KFold(n_splits=n_splits, shuffle=True, random_state=seed) 
    return [(ids[train], ids[valid]) for train, valid in splitting.split(ids)]

