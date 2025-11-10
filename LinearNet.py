from torch import nn
import torch
import math

nz = 100
nf = 64
nc = 3
samples = 1


class LinearNet(nn.Module):
    def __init__(self, wordCount, inFeatures, hiddenFeatures, outFeatures, name, device="cpu"):
        super(LinearNet, self).__init__()
        self.device = device
        self.name = name
        self.embed =    nn.Embedding(wordCount,3, device=device)
        self.out =      nn.Sequential(
            nn.Conv1d(inFeatures * 3, hiddenFeatures, 5),
            nn.Linear(hiddenFeatures, hiddenFeatures, device=device),
            nn.LeakyReLU(),
            nn.Linear(hiddenFeatures, outFeatures, device=device),
            nn.Sigmoid()
        )

    def setDevice(device):
        self.device = device
        self = self.to(device)
        for layer in self.children():
            layer = layer.to(device)


    def forward(self, x):
        x = self.embed(x)
        x = x.reshape(1,-1, 1)
        x = self.out(x)
        return x


if (__name__ == "__main__"):
    net = Net(15,15,2)

    wordData = torch.randint(0,14,(1,15))
    out = net(wordData)
    print(out.shape)