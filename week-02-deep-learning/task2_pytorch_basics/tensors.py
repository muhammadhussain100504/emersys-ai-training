import torch

a = torch.tensor([[1., 2.], [3., 4.]])
b = torch.ones(2, 2)

print(a + b, a * b)            # element-wise
print(a @ b)                   # matrix multiply
print(a.shape, a.dtype)
print(a.reshape(4), a.T)       # reshape / transpose
print(a.mean(), a.sum(dim=0))  # reductions
print(a[0, 1], a[:, 0])        # indexing

x = torch.randn(8, 3, 32, 32)  # batch of 8 RGB 32x32 images: (N, C, H, W)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

x = torch.randn(4, 3).to(device)
model = torch.nn.Linear(3, 2).to(device)
out = model(x)          # works because both are on `device`
print(out.device)

import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)      # returns raw logits (no softmax needed with CrossEntropyLoss)

model = MLP(20, 64, 3)
print(model)
print(sum(p.numel() for p in model.parameters()), "parameters")