from torch import nn
import torch
import math

nz = 100
nf = 64
nc = 3
samples = 1


class CharacterRNNNet(nn.Module):
    def __init__(self, dictionaryLen:int, name, outFeatures, device="cpu"):
        super(CharacterRNNNet, self).__init__()
        self.dictionaryLen = dictionaryLen
        self.embedCount = 10
        self.outFeatures = outFeatures
        self.name = name
        self.device = device

        self.embed = nn.Embedding(dictionaryLen, self.embedCount, device=device)
        self.gru = nn.GRU(self.embedCount, 10, 2, bias=False, device=device)
        self.out = nn.Linear(10, outFeatures, device=device)

    def setDevice(device):
        self.device = device
        self = self.to(device)
        for layer in self.children():
            layer = layer.to(device)


    def forward(self, char, hidden=None, train=True):
        if (hidden == None):
            hidden = torch.zeros(2,10, device=self.device)
        x = self.embed(char.reshape(-1))
        x, history = self.gru(x, hidden)
        x = self.out(x)
        return x, history

class CertaintyNet(nn.Module):
    def __init__(self, device="cpu"):
        super(CertaintyNet, self).__init__()
        self.dictionaryLen = dictionaryLen
        self.embedCount = 10
        self.outFeatures = outFeatures
        self.name = name
        self.device = device

        self.embed = nn.Embedding(dictionaryLen, self.embedCount, device=device)
        self.gru = nn.GRU(self.embedCount, 50, 4, bias=False, dropout=0.05, device=device)
        self.out - nn.Linear(50, out_features)

    def setDevice(device):
        self.device = device
        self = self.to(device)
        for layer in self.children():
            layer = layer.to(device)


    def forward(self, word, hidden=None, train=True):
        if (hidden == None):
            hidden = torch.zeros(10,self.outFeatures, device=self.device)
        embedded = self.embed(word.reshape(-1))
        return self.gru(embedded, hidden)






if (__name__ == "__main__"):
    Predictnet = PredictNet(15,5,2)

    wordData = torch.randint(0,14, (4,5))
    out = Predictnet(wordData)
    print(out.shape)