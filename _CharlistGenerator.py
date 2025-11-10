from torch import nn
import torch.nn.functional as F
import torch
import pandas as pd
import re

data = pd.read_csv("./Data/train.csv")

data = list(data.loc[:,"full_text"])

charList = {}

for char in list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    charList[char] = 1

for row in data:
    chars = list(row)
    for char in chars:
        if (char in charList):
            charList[char] += 1
        else:
            charList[char] = 1

# charList = {key: val for key, val in charList.items() if val > 50 and key != ""}
charList = dict(sorted(charList.items(), key=lambda x:x[1], reverse=True))

print(list(charList.keys())[:50])

f = open("./Data/CharListGenerated.txt", "w")
f.write('\n'.join(list(charList.keys())))
f.close()