from torch import nn
import torch
import math

nz = 100
nf = 64
nc = 3
samples = 1


class PuncNet(nn.Module):
    def __init__(self, punctuationCount, name, device="cpu"):
        super(PuncNet, self).__init__()
        self.name = name
        self.device = device

        self.net = nn.Sequential(
            nn.Linear(punctuationCount, 50, device=device),
            nn.LeakyReLU(),
            nn.Linear(50, 50, device=device),
            nn.LeakyReLU(),
            nn.Linear(50, 1, device=device),
            nn.Sigmoid()
        )

    def setDevice(device):
        self.device = device
        self = self.to(device)
        for layer in self.children():
            layer = layer.to(device)


    def forward(self, puncIn):
        return self.net(puncIn)



# if (__name__ == "__main__"):
    