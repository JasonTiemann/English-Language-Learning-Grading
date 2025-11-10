from LinearNet import LinearNet
from MetricLinearNet import MetricLinearNet 
from CharacterLinearNet import CharacterLinearNet
from PunctuationNet import PuncNet
import random
import os
from torch import nn
import torch
import traceback
import torch.nn.functional as F
import pandas as pd
import re
from pathlib import Path

device = "cuda"
sentenceLen = 500
charSentenceLen = 2500

Tensor = torch.cuda.FloatTensor if device=="cuda" else torch.FloatTensor
IntTensor = torch.cuda.IntTensor if device=="cuda" else torch.IntTensor

data = pd.read_csv("./Data/train.csv")
dataIn = list(data.loc[:,"full_text"])
dataOut = data.loc[:,["cohesion","syntax","vocabulary","phraseology","grammar","conventions"]]
dataSplit = len(dataIn) // 20
testDataIn = dataIn[:dataSplit]
testDataOut = dataOut[:dataSplit]

wordlist = ["[PAD]","[UNK]"]
wordlist.extend(list(",.?!-_;:'\""))
wordlist.extend(["[SPACER]"])
f = open("./Data/WordListGenerated.txt", "r")
wordlist.extend(re.findall("[a-z]+", f.read().lower()))
f.close()

CharList = ['[PADDING]','[NOTFOUND]']
CharList.extend(list(" etoansihrlducymgwpfbvk.,I'TxjSAWFMBEHN\"OGqPzY_C?DL-;10:R2UJ/3K!54V8)(97%6`$XQ&#+*Z\\[]=~\{\}><"))

puncList = list(",.?!-_;:'/\\\"@#$%^&*[]<>()=+|")

def LinearParseSentence(sentence):
    words = re.findall("([a-z]+|[,.?!-_;:'\"])", sentence, re.IGNORECASE)
    parsedSentence = []
    for i in range(sentenceLen):
        if (i < len(words)):
            if (words[i] in wordlist):
                parsedSentence.append(wordlist.index(words[i]))
            else:
                parsedSentence.append(1)
        else:
            parsedSentence.append(0)

    return IntTensor(parsedSentence)

def MetricLinearParseSentence(sentence):
    allWordsCount = len(re.findall("([a-z']+)", sentence, re.IGNORECASE))
    singleWordsCount = len(re.findall("([a-z]+)", sentence, re.IGNORECASE))
    contractionsCount = allWordsCount - singleWordsCount
    charCount = len(sentence)
    punctuationCount = len(re.findall("([\.?!;:,])", sentence))
    capitalCount = len(re.findall("([A-Z])", sentence))

    return Tensor([allWordsCount/1000, singleWordsCount/1000, contractionsCount/1000, charCount/5000, punctuationCount/100, capitalCount/100])

def PunctuationParseSentence(sentence):
    return Tensor([sentence.count(punc)/10 for punc in puncList])
    
def CharacterLinearParseSentence(sentence):
    chars = list(sentence)
    parsedSentence = []
    for i in range(charSentenceLen):
        if (i < len(chars)):
            if (chars[i] in CharList):
                parsedSentence.append(CharList.index(chars[i]))
            else:
                parsedSentence.append(1)
        else:
            parsedSentence.append(0)
    return IntTensor(parsedSentence)


def ConvertOutputToGrade(output):
    return output.mean() * 5


netOutputs = [
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions"
]

parsers = [
    LinearParseSentence,
    MetricLinearParseSentence,
    CharacterLinearParseSentence,
    PunctuationParseSentence
]

netGroups = [
    [LinearNet(len(wordlist), sentenceLen, 500, 1, "Linear"+name, device=device) for name in netOutputs],
    [MetricLinearNet(6, 50, 1, "MetricLinear"+name, device=device) for name in netOutputs],
    [CharacterLinearNet(len(CharList), charSentenceLen, 1, "CharacterLinear"+name, device=device) for name in netOutputs],
    [PuncNet(len(puncList), "Punctuation"+name, device=device) for name in netOutputs]
]

[[net.eval() for net in netGroup] for netGroup in netGroups]

for i in range(len(netGroups)):
    for j in range(len(netGroups[i])):
        netGroups[i][j].load_state_dict(torch.load(f"./Nets/{netGroups[i][j].name}NetData.net"))


error = [0] * len(netOutputs)
for inData, outData in zip(testDataIn, testDataOut.to_numpy()):
    outputs = [0] * len(netOutputs)
    for i in range(len(netGroups)):
        for j in range(len(netGroups[i])):
            outputs[j] += ConvertOutputToGrade(netGroups[i][j](parsers[i](inData))) / len(netGroups)
    
    for i in range(len(error)):
        error[i] += abs(outData[i] - outputs[i]) / len(testDataIn)

    print([round(x.item(),2) for x in outputs])
    print(outData)
    print()

print("Average Errors")
for i in range(len(netOutputs)):
    print(f"{netOutputs[i]}: {error[i]}")