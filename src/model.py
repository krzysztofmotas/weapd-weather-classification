from torch import nn
from torchvision import models


def build_model(name, class_count, pretrained=True):
    weights = "DEFAULT" if pretrained else None
    if name == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, class_count)
        return model, model.fc
    if name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, class_count)
        return model, model.classifier[-1]
    raise ValueError(f"Nieobsługiwany model: {name}")
