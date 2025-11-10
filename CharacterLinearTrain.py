from CharacterLinearNet import *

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
outputSize = 1
torch.manual_seed(999)
torch.backends.cudnn.deterministic = True

sentenceLen = 2500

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
    torch.save(net.state_dict(), f"{dir}CharacterLinear{netName}NetData.net")
    Log(f"{netName} Net Saved")


data = pd.read_csv("./Data/train.csv")

dataIn = list(data.loc[:,"full_text"])
dataOut = data.loc[:,["cohesion","syntax","vocabulary","phraseology","grammar","conventions"]]

dataSplit = len(dataIn) // 20

trainDataIn = dataIn[dataSplit:]
trainDataOut = dataOut[dataSplit:]

testDataIn = dataIn[:dataSplit]
testDataOut = dataOut[:dataSplit]

lossFn = nn.MSELoss()


CharList = ['[PADDING]','[NOTFOUND]']
CharList.extend(list(" etoansihrlducymgwpfbvk.,I'TxjSAWFMBEHN\"OGqPzY_C?DL-;10:R2UJ/3K!54V8)(97%6`$XQ&#+*Z\\[]=~\{\}><"))

def ParseSentence(sentence):
    chars = list(sentence)
    parsedSentence = []
    for i in range(sentenceLen):
        if (i < len(chars)):
            if (chars[i] in CharList):
                parsedSentence.append(CharList.index(chars[i]))
            else:
                parsedSentence.append(1)
        else:
            parsedSentence.append(0)
    parsedSentence = [x/len(CharList) for x in parsedSentence]
    return Tensor(parsedSentence)


def ConvertOutputToGrade(output):
    return output.mean() * 5

def TrainBatch(net, inData, outData):
    lossTotal = 0
    lossCount = 0
    for inDatum,outDatum in zip(inData, outData):
        sentence = ParseSentence(inDatum)
        
        predict = net(sentence)
        loss = lossFn(ConvertOutputToGrade(predict), Tensor([outDatum]).mean())
        loss.backward()

        lossTotal += loss
        lossCount += 1
        loss = lossTotal/max(lossCount,1)

        # Log(f'{net.name} | Loss {loss:07.5f}',end='\r')

    return lossTotal/lossCount

def CreateOutput(nets, dataIn, dataOut):
    losses = [0 for net in nets]
    count = 0 
    for inDatum, outdatum in zip(dataIn, dataOut):
        count+=1
        sentence = ParseSentence(inDatum)
        output = [net(sentence).mean() for net in nets] 
        predictOut = [round(float(ConvertOutputToGrade(x).item()),1) for x in output]
        for i in range(len(nets)):
            losses[i] += abs(ConvertOutputToGrade(output[i]).item() - outdatum[i])

        Log(f"Prediction: {predictOut}")
        Log(f"Actual    : {list(outdatum)}\n\n")

    for i in range(len(nets)):
        Log(f"Final {nets[i].name} Loss : {losses[i]/count}")

def JudgeNets(epoch, nets, dataIn, dataOut):
    losses = [0 for net in nets]
    count = 0 
    for inDatum, outdatum in zip(dataIn, dataOut):
        count+=1
        sentence = ParseSentence(inDatum)
        output = [net(sentence).mean() for net in nets] 
        for i in range(len(nets)):
            losses[i] += abs(ConvertOutputToGrade(output[i]).item() - outdatum[i])
    
    lossPrint = f"Epoch {epoch} | "
    for i in range(len(nets)):
        lossPrint +=  f"{nets[i].name} : {losses[i]/(count): 5.4f} | " 

    Log(lossPrint)



netNames = [
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions"
]

nets = [CharacterLinearNet(len(CharList), sentenceLen, 1500, 500, name, device=device) for name in netNames]

filesExist = True
for net in nets:
    if os.path.exists(f"./Nets/CharacterLinear{net.name}NetData.net"):
        net.load_state_dict(torch.load(f"./Nets/CharacterLinear{net.name}NetData.net"))
    else:
        filesExist = False

if (filesExist):
    [net.eval() for net in nets]
    CreateOutput(nets, testDataIn, list(testDataOut.to_numpy()))
else:
    [net.train() for net in nets]
    optimizers = [torch.optim.RMSprop(net.parameters(), lr=0.000005) for net in nets]
    epochOut = 0
    losses = [0 for net in nets]
    try:
        for epoch in range(5000):
            epochOut = epoch
            # print(f"Epoch {epoch}")
            for i in range(len(nets)):
                if (epoch % 50 == 0 and epoch > 0):
                    saveNet(nets[i], nets[i].name, f"Epoch{epoch}")

                dataRange = list(range(len(trainDataIn)))
                random.shuffle(dataRange)
                dataRange = dataRange[:25]

                dataIn = [trainDataIn[x] for x in dataRange]
                dataOut = [trainDataOut.iloc[x][i] for x in dataRange]

                optimizers[i].zero_grad()
                loss = TrainBatch(nets[i], dataIn, dataOut)
                losses[i] += loss
                optimizers[i].step()

            [net.eval() for net in nets]
            JudgeNets(epoch, nets, testDataIn[:10], list(testDataOut.to_numpy()[:10]))
            [net.train() for net in nets]
            

    except KeyboardInterrupt:
        Log("Keyboard Interrupt")
    except:
        traceback.print_exc()
    if (epochOut > 50):
        [saveNet(net, net.name) for net in nets]