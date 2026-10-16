def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()  # (1) Model ko training mode par dalna
    total_loss, correct, n = 0.0, 0, 0
    
    for xb, yb in loader:  # (2) DataLoader se ek-ek batch uthana
        xb, yb = xb.to(device), yb.to(device)  # (3) Data aur labels ko device (CPU/GPU) par bhejna

        optimizer.zero_grad()  # (4) Purane gradients ko zero karna
        
        logits = model(xb)  # (5) Forward pass: Model se predictions (logits) nikalna
        
        loss = criterion(logits, yb)  # (6) Loss calculation: Dekhna model kitna ghalat hai
        
        loss.backward()  # (7) Backpropagation: Loss se gradients calculate karna
        
        optimizer.step()  # (8) Optimizer step: Weights ko update karna
        
        # --- (9) Metrics track karna (Loss aur Accuracy count karna) ---
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        n += xb.size(0)
        
    return total_loss / n, correct / n

import torch
@torch.no_grad()                        # no gradient tracking: faster, less memory
def evaluate(model, loader, criterion, device):
    model.eval()                        # disables dropout, freezes batchnorm stats
    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        n += xb.size(0)
    return total_loss / n, correct / n  

