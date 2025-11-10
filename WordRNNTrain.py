from WordRNNNet import *

import random
import os

from torch import nn
import torch
import traceback
import torch.nn.functional as F
import pandas as pd
import re

device = "cuda"
outputSize = 1
torch.manual_seed(555)
torch.backends.cudnn.deterministic = True

Tensor = torch.cuda.FloatTensor if device=="cuda" else torch.FloatTensor
IntTensor = torch.cuda.IntTensor if device=="cuda" else torch.IntTensor
processorTorch = torch.cuda if device=="cuda" else torch

torch.autograd.set_detect_anomaly(True)

# My Box
def Log(thing, end ='\r\n'):
    print(thing, end = end)
# NoteBook
# def Log(thing, end='\r\n'):
#     os.system(f" echo '{thing}'")

def saveNet(net, netName, version=""):
    dir = f"./Nets/{version+'/' if version != '' else ''}"
    Path(dir).mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), f"{dir}{netName}NetData.net")
    Log(f"{netName}Net Saved")


data = pd.read_csv("./Data/train.csv")

dataIn = list(data.loc[:,"full_text"])
dataOut = data.loc[:,["cohesion","syntax","vocabulary","phraseology","grammar","conventions"]]

dataSplit = len(dataIn) // 20

trainDataIn = dataIn[dataSplit:]
trainDataOut = dataOut[dataSplit:]

testDataIn = dataIn[:dataSplit]
testDataOut = dataOut[:dataSplit]

wordlist = ["[UNK]"]

wordlist.extend(list(",.?!-_;:'\""))
wordlist.extend(["[SPACER]","[SPACER]","[SPACER]","[SPACER]","[SPACER]","[SPACER]","[SPACER]"])

f = open("./Data/WordListGenerated.txt", "r")
wordlist.extend(re.findall("[a-z]+", f.read().lower()))
f.close()

def GetCertainty(a, b):
    return min(a,b)/max(a,b,0.0000000000000000000001)

def ParseSentence(sentance):
    words = re.findall("([a-z']+|[,.?!-_;:'\"])", sentance, re.IGNORECASE)
    wordValues = []
    for word in words:
        wordValues.append(wordlist.index(word) if word in wordlist else 0)
        
    return IntTensor(wordValues)


def ConvertOutputToGrade(output):
    return output.mean() * 5

def TrainBatch(net, inData, outData):
    predLossTotal = 0
    predLossCount = 0
    certLossTotal = 0
    certLossCount = 0
    for inDatum,outDatum in zip(inData, outData):
        sentence = ParseSentence(inDatum)
        
        history = None
        i=0
        for word in sentence:
            i+=1
            predict, history = net(word)
            if (i < 5): continue
            predict = predict.reshape(-1)
            predLoss = torch.abs(predict[0] - (outDatum/5))
            predLoss.backward(retain_graph=True)

            predLossTotal += predLoss
            predLossCount += 1
            predLoss = predLossTotal/max(predLossCount,1)

            Log(f'{net.name} | PredLoss {predLoss:07.5f}',end='\r')

    return predLossTotal/predLossCount

def CreateOutput(nets, dataIn, dataOut):
    for inDatum, outdatum in zip(dataIn, dataOut):
        sentence = ParseSentence(inDatum)
        history = None
        i = 0
        for word in sentence:
            i+=1
            output, _ = nets[0](word, history)
            predictOut = [ConvertOutputToGrade(x).item() for x in output]
            # certaintyOut = [x[1] for x in output]

            if (i % 10 == 0):
                Log(f"Word: {i}")
                Log(f"Prediction: {predictOut}")
                # Log(f"Certainty : {certaintyOut}")
                Log(f"Actual    : {list(outdatum)}\n\n")



netNames = [
    "Cohesion",
    # "Syntax",
    # "Vocabulary",
    # "Phraseology",
    # "Grammar",
    # "Conventions"
]

nets = [PredictNet(len(wordlist), name, 1, device=device) for name in netNames]

filesExist = True
for net in netNames:
    if not os.path.exists(f"./Nets/{net}NetData.net"):
        filesExist = False

if (filesExist):
    Log ("Loading Nets")
    [net.load_state_dict(torch.load(f"./Nets/{net.name}NetData.net")) for net in nets]
    [net.eval() for net in nets]
    CreateOutput(nets, testDataIn, list(testDataOut.to_numpy()))
else:
    [net.train() for net in nets]
    optimizers = [torch.optim.Adagrad(net.parameters(), lr=0.01, lr_decay=0.0001) for net in nets]

    lossFn = nn.MSELoss()
    epochOut = 0
    try:
        for epoch in range(1500):
            epochOut = epoch
            print(f"Epoch {epoch}")
            for i in range(len(nets)):
                if (epoch % 50 == 0 and epoch > 0):
                    saveNet(nets[i], nets[i].name, f"Epoch{epoch}")

                dataRange = list(range(len(trainDataIn)))
                random.shuffle(dataRange)
                dataRange = dataRange[:5]

                dataIn = [trainDataIn[x] for x in dataRange]
                dataOut = [trainDataOut.iloc[x][i] for x in dataRange]

                TrainBatch(nets[i], dataIn, dataOut)

                optimizers[i].step()
                optimizers[i].zero_grad()
                nets[i].zero_grad()

                print()

    except KeyboardInterrupt:
        Log("Keyboard Interrupt")
    except:
        traceback.print_exc()
    if (epochOut > 0 ):
        [saveNet(net, net.name) for net in nets]