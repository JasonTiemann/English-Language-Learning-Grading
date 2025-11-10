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
    dir = f"./Nets/Punctuation{version+'/' if version != '' else ''}"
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

puncList = list(",.?!-_;:'/\\\"@#$%^&*[]<>()=+|")

lossFn = nn.MSELoss()


def ParseSentence(sentence):
    return Tensor([sentence.count(punc)/10 for punc in puncList])

def ConvertOutputToGrade(output):
    return output.mean() * 5

def TrainBatch(net, inData, outData):
    lossTotal = 0
    lossCount = 0
    for inDatum,outDatum in zip(inData, outData):
        sentence = ParseSentence(inDatum)
        
        predict = net(sentence)
        predict = predict.reshape(-1)
        loss = lossFn(ConvertOutputToGrade(predict), Tensor([outDatum]))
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
        count  += 1
        sentence = ParseSentence(inDatum)
        output = [ConvertOutputToGrade(net(sentence)) for net in nets] 
        predictOut = [round(x.item(),2) for x in output]

        for i in range(len(nets)):
            losses[i] += abs(output[i].item() - outdatum[i])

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
    
    lossPrint = f"Epoch {epoch}"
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

nets = [PuncNet(len(puncList), name, device=device) for name in netNames]

filesExist = True
for net in netNames:
    if not os.path.exists(f"./Nets/Punctuation{net}NetData.net"):
        filesExist = False

if (filesExist):
    Log ("Loading Nets")
    [net.load_state_dict(torch.load(f"./Nets/Punctuation{net.name}NetData.net")) for net in nets]
    [net.eval() for net in nets]
    CreateOutput(nets, testDataIn, list(testDataOut.to_numpy()))
else:
    [net.train() for net in nets]
    optimizers = [torch.optim.Adagrad(net.parameters(), lr=0.001, lr_decay=0.0001) for net in nets]

    epochOut = 0
    try:
        for epoch in range(1500):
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

                TrainBatch(nets[i], dataIn, dataOut)

                optimizers[i].step()
                optimizers[i].zero_grad()


            [net.eval() for net in nets]
            JudgeNets(epoch, nets, testDataIn[:10], list(testDataOut.to_numpy()[:10]))
            [net.train() for net in nets]

    except KeyboardInterrupt:
        Log("Keyboard Interrupt")
    except:
        traceback.print_exc()
    if (epochOut > 50):
        [saveNet(net, net.name) for net in nets]