from lexical_diversity import lex_div as ld
import textstat
from dataLoader import data
from helper import parallel_data
import spacy
import pandas as pd
from pathlib import Path

features_dir = Path(__file__).resolve().parent.parent / "features"
nlp = spacy.load('en_core_web_sm')

def tok_depth(token):
    depth = 0
    while token.head != token: # as long as the head is not the root of the tree
        token = token.head # asign the head to be the next token
        depth+=1 # and add one up on the depth
    return depth

# defined features: average sentence and word length, number of total words and lexical complexity
def get_features(doc):
    all_words = []
    words_per_sent = []
    depth_per_sent = []
    mattr = []
    difficult_words = set(textstat.difficult_words_list(doc.text)) # using textstat library to find the difficult words in each document
    
    for sent in doc.sents:
        words = [tok for tok in sent if tok.is_alpha] # filtering out everything that is not alphabetical
        if not words:
            continue
        all_words.extend(words)
        words_per_sent.append(len(words))
        depth_per_sent.append(max(tok_depth(w) for w in words))

    words_wo_names = [w for w in all_words if w.pos_ != "PROPN"]
    dw_found = sum(1 for w in words_wo_names if w.text.lower() in difficult_words) 
    mattr.append(ld.mattr([ w.text.lower() for w in all_words], window_length=50))
    return {"ASL": sum(words_per_sent)/len(words_per_sent),
            "AWL": sum(len(w.text) for w in all_words)/len(all_words),
            "NW": len(all_words),
            "LC": sum(depth_per_sent)/len(depth_per_sent),
            "MATTR": sum(mattr)/(len(mattr)),
            "DW": dw_found/len(words_wo_names)}

def extract_features(texts, ids, labels):
    rows = []
    for doc, text_id, level in zip(nlp.pipe(texts), ids, labels):
        row = {"text_id": text_id, "level": level}
        row.update(get_features(doc))
        rows.append(row)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    t, y, g = parallel_data(data)
    df_features = extract_features(texts=t, labels=y, ids=g)
    features_dir.mkdir(parents=True, exist_ok=True)
    df_features.to_csv(features_dir/"features.csv", index=False)
    print(df_features.drop(columns="text_id").groupby("level", sort=False).agg(["mean", "std"]))