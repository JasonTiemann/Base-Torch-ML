from Net import Net

import random
import os

from torch import nn
import torch
import traceback

device = "cuda"
samples = 1
# torch.manual_seed(999)

Tensor = torch.cuda.FloatTensor if device=="cuda" else torch.FloatTensor

torch.autograd.set_detect_anomaly(True)

def saveNet(net):
    torch.save(net, "./NetData.net")
    print("Net Saved")


if (os.path.exists("./NetData.net")):
    print ("Loading Net")
    net = torch.load(f"./NetData.net")
else:
    net =  Net(2,1)

if device=="cuda":
    net.cuda()
    
optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.8, dampening=0, weight_decay=0.001, nesterov=True)
lossFn = nn.MSELoss()

data = [
    [[0,0],[0]],
    [[0,1],[1]],
    [[1,0],[1]],
    [[1,1],[0]],
]

lossTotal = 0
lossCount = 0

try:
    for epoch in range(500):
        if (epoch % 50 == 0 and epoch > 0):
            saveNet(net)

        
        currentLoss = lossTotal/max(lossCount,1)
        print(f'{epoch}  - Loss:{currentLoss:07.5f}',end='\r')
        
        for datum in data:
            net.zero_grad()
            inData = datum[0]
            outData = datum[1]

            predict = net(Tensor(inData))

            loss = lossFn(Tensor(predict), Tensor(outData))
            loss.backward()
            optimizer.step()

            lossTotal += loss
            lossCount += 1

except KeyboardInterrupt:
    print("Keyboard Interrupt: Saving Gans")
    saveNet(net)
except:
    traceback.print_exc()
    saveNet(net)