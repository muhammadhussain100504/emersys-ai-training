import torch
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
x, target = torch.tensor(3.0), torch.tensor(10.0)

pred = w * x + b            # forward
loss = (pred - target) ** 2 # loss
loss.backward()             # backprop: fills w.grad and b.grad
print(w.grad, b.grad)       # dL/dw = 2*(pred-target)*x, dL/db = 2*(pred-target)