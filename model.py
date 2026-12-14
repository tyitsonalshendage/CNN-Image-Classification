import torch.nn as nn

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(3,32),(32,64),(64,128)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128*4*4,256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256,10))
    def forward(self,x):
        return self.classifier(self.features(x))
