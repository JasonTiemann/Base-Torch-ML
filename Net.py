from torch import nn
import torch
import math

nz = 100
nf = 64
nc = 3
samples = 1


class Net(nn.Module):
    def __init__(self, inFeatures, outFeatures, device="cpu"):
        super(Net, self).__init__()
        self.device = device
        
        self.mainNet = nn.Sequential(
            nn.Linear(inFeatures, inFeatures * 2),
            nn.Linear(inFeatures * 2, inFeatures * 4),
            nn.Linear(inFeatures * 4, outFeatures),
            nn.Tanh()
        )

    def setDevice(device):
        self.device = device
        self = self.to(device)
        for layer in self.children():
            layer = layer.to(device)


    def forward(self, x):
        x = self.mainNet(x)
        return x


if (__name__ == "__main__"):
    net = Net(5)

    inData = torch.rand((5))
    out = net(inData)
    print (out.shape)