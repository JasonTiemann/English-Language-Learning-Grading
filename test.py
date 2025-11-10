from torch import nn
import torch


a = nn.Conv1d(10, 1, 2)
b = torch.rand(1,10)

print(b)
print(a(b.reshape(1,-1,1)))