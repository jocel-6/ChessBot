"""defines neural network architecture
board tensor is (B, 18, 8, 8)
ouput is (B, 3), for probability of win, draw, and loss"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ChessValueCNN(nn.Module):
    # small cnn that takes board tensor and outputs logits of (B, 3) representing class 0, 1, 2, for win, draw, loss respetively(based on side-to-move)

    def __init__(self, in_channels: int = 18, hidden: int = 64):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1) # layer 1
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1) # FIX: typo "kearnel_size"

        # BatchNorm helps training stability and speed by normalizing activations per channel
        self.bn1 = nn.BatchNorm2d(hidden)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.bn3 = nn.BatchNorm2d(hidden)

        #global average pooling first to collapse 8x8 into single vector
        # aka full-connected layer, convert conv output (B, hidden, 8, 8) into (B, hidden) w global average pooling
        self.fc = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: float tensor (B, 18, 8, 8)
        # returns logits (B, 3) - raw scores not probability
        #when logits=model(x) is called, model.forward(x) is called under hood
        # forward prop

        # relu activations after producing shape of layer and batch normalization
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # global average pooling, average of height and width to make shape (B, hidden)
        x = x.mean(dim=(2,3))

        # output logits
        # maps (B, hidden) =>(B, 3)
        logits = self.fc(x)
        return logits
