from pathlib import Path
import pandas as pd 
from sklearn.model_selection import train_test_split
import unicodedata

pathRaw = Path("/home/gusschunju@GU.GU.SE/AdvancedML/Project/dataRaw/data")
pathOut = Path("/home/gusschunju@GU.GU.SE/AdvancedML/Project/data")

levels = ["Elementary", "Intermediate", "Advanced"] # name of the levels are the columns in each file

# I want a dictionary with all the text in this design
# {text_ID : {elementary : [full_text], {intermediate : [full_text]}, {advanced : [full_text]}}, ... }
def getDF (path):
    data = {}
    i = 1
    for file in list(sorted(pathRaw.glob("*.csv"))):
        # working through the right encodings
        text = file.read_text(encoding="mac_roman") 
        (pathOut/file.name).write_text(text, encoding="utf-8")
        df = pd.read_csv(pathOut/file.name)
        df.columns = df.columns.str.strip() # some irregularites with spaces infornt or after the level names
        data[i] = {} # creating the text ID, one for each article so each ID has three texts one for each readability level
        for level in levels:
            lines = []
            for line in df[level].dropna():
                line = unicodedata.normalize("NFKC", line)
                line = line.replace("\n", " ")
                lines.append(line)
            data[i][level] = lines
        i += 1
    return data

data = getDF(pathRaw)

# creating train test split
# no validation set because I will use grouped cross-validation
# keeping a random state and splitting 80/20
IDs = list(data.keys())
train_IDs, test_IDs = train_test_split(IDs, train_size = 0.8, random_state=42)
# Using the IDs to make sure every article group stays intact otherwise I would possibly have data leakage
train = {id : data[id] for id in train_IDs}
test = {id : data[id] for id in test_IDs}





    
