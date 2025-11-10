from torch import nn
import torch.nn.functional as F
import torch
import pandas as pd
import re

data = pd.read_csv("./Data/train.csv")

data = list(data.loc[:,"full_text"])

wordList = {}

for row in data:
    words = re.findall("[a-z']+", row.lower())
    for word in words:
        if (word in wordList):
            wordList[word] += 1
        else:
            wordList[word] = 1

wordList = {key: val for key, val in wordList.items() if val > 50 and key != ""}
wordList = dict(sorted(wordList.items(), key=lambda x:x[1], reverse=True))

print(list(wordList.keys())[:50])

f = open("./Data/WordListGenerated.txt", "w")
f.write('\n'.join(list(wordList.keys())))
f.close()