from torch import nn
import torch
import math

nz = 100
nf = 64
nc = 3
samples = 1


class MetricLinearNet(nn.Module):
    def __init__(self, inFeatures, hiddenFeatures, outFeatures, name, device="cpu"):
        super(MetricLinearNet, self).__init__()
        self.device = device
        self.name = name
        self.out =      nn.Sequential(
            nn.Linear(inFeatures, hiddenFeatures, device=device),
            nn.LeakyReLU(),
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
        x = x.reshape(1,1,-1)
        x = self.out(x)
        return x


if (__name__ == "__main__"):
    net = Net(15,15,2)

    wordData = torch.randint(0,14,(1,15))
    out = net(wordData)
    print(out.shape)