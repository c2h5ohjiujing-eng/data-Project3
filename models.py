"""面向 32×32 CIFAR-10 图像的两个从零训练的 CNN。"""
import torch
from torch import nn


class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 128),
                                        nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


class SE(nn.Module):
    """Squeeze-and-Excitation：全局池化后学习通道权重。"""
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(channels, max(4, channels // reduction), 1),
                                  nn.ReLU(),
                                  nn.Conv2d(max(4, channels // reduction), channels, 1),
                                  nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class ImprovedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout in [(3, 32), (32, 64), (64, 128)]:
            layers.extend([
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                SE(cout), nn.MaxPool2d(2), nn.Dropout2d(0.10)])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(0.25), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name):
    if name not in {"baseline", "improved"}:
        raise ValueError("Unknown model: " + name)
    return BasicCNN() if name == "baseline" else ImprovedCNN()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
