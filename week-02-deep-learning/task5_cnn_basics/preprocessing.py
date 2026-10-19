import torch
from torchvision import transforms

image_transform = transforms.Compose([
    transforms.ToTensor()
])
