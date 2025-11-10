from CharacterRNNNet import *

import random
import os
import sys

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
    torch.save(net.state_dict(), f"{dir}CharacterRNN{netName}NetData.net")
    Log(f"{netName}Net Saved")


data = pd.read_csv("./Data/train.csv")

dataIn = list(data.loc[:,"full_text"])
dataOut = data.loc[:,["cohesion","syntax","vocabulary","phraseology","grammar","conventions"]]

dataSplit = len(dataIn) // 20

trainDataIn = dataIn[dataSplit:]
trainDataOut = dataOut[dataSplit:]

testDataIn = dataIn[:dataSplit]
testDataOut = dataOut[:dataSplit]

CharList = ['[NULL]']
CharList.extend(list(" etoansihrlducymgwpfbvk.,I'TxjSAWFMBEHN\"OGqPzY_C?DL-;10:R2UJ/3K!54V8)(97%6`$XQ&#+*Z\\[]=~\{\}><"))

def ParseSentence(sentence):
    return IntTensor([CharList.index(x) if x in CharList else 0 for x in list(sentence)])


def ConvertOutputToGrade(output):
    return output.mean() * 5

def TrainBatch(net, inData, outData):
    lossTotal = 0
    lossCount = 0
    batch = 0
    for inDatum,outDatum in zip(inData, outData):
        batch += 1
        sentence = ParseSentence(inDatum)
        senLen = len(sentence)
        
        finalLossTotal = 0
        finalLossCount = 0
        history = None
        i = 0
        for char in sentence:
            i+=1
            predict, history = net(char)

            if (i < 25): 
                continue 
            if (i>500): break

            predict = predict.reshape(-1)
            loss = torch.abs(ConvertOutputToGrade(predict) - outDatum)
            loss.backward(retain_graph=True)

            lossTotal += loss
            lossCount += 1
            loss = lossTotal/max(lossCount,1)
        
        finalLossTotal += loss
        finalLossCount += 1

        Log(f'{net.name} | Batch {batch} | Loss {finalLossTotal/finalLossCount:07.5f}',end='\r')

    return lossTotal/lossCount

def CreateOutput(nets, dataIn, dataOut):
    # for inDatum, outdatum in zip(dataIn, dataOut):
    #     sentence = ParseSentence(inDatum)
    #     history = None
    #     i = 0
    #     for word in sentence:
    #         i+=1
    #         output, _ = nets[0](word, history)
    #         predictOut = [ConvertOutputToGrade(x).item() for x in output]
    #         # certaintyOut = [x[1] for x in output]

    #         if (i % 10 == 0):
    #             Log(f"Word: {i}")
    #             Log(f"Prediction: {predictOut}")
    #             # Log(f"Certainty : {certaintyOut}")
    #             Log(f"Actual    : {list(outdatum)}\n\n")
    Log("NOT IMPLEMENTED YET")



netNames = [
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions"
]

nets = [CharacterRNNNet(len(CharList), name, 1, device=device) for name in netNames]

filesExist = True
for net in netNames:
    if not os.path.exists(f"./Nets/CharacterRNN{net}NetData.net"):
        filesExist = False

if (filesExist):
    Log ("Loading Nets")
    [net.load_state_dict(torch.load(f"./Nets/CharacterRNN{net.name}NetData.net")) for net in nets]
    [net.eval() for net in nets]
    CreateOutput(nets, testDataIn, list(testDataOut.to_numpy()))
else:
    [net.train() for net in nets]
    optimizers = [torch.optim.RMSprop(net.parameters(), lr=0.001) for net in nets]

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

                optimizers[i].zero_grad()
                TrainBatch(nets[i], dataIn, dataOut)
                optimizers[i].step()

                print()

    except KeyboardInterrupt:
        Log("Keyboard Interrupt")
    except:
        traceback.print_exc()
    if (epochOut > 2 ):
        [saveNet(net, net.name) for net in nets]