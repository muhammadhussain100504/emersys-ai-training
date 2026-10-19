"""Training / validation / testing loops."""
import torch


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()                                   # enable dropout + batchnorm updates
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad()                       # 1. clear old gradients
        logits = model(x)                           # 2. forward pass
        loss = criterion(logits, y)                 # 3. loss
        loss.backward()                             # 4. backpropagation
        optimizer.step()                            # 5. update weights

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()                                    # no gradients: faster, less memory
def evaluate(model, loader, criterion, device):
    model.eval()                                    # disable dropout, freeze batchnorm stats
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device, max_wrong: int = 12):
    """Collect all predictions plus a few misclassified images for inspection."""
    model.eval()
    preds, labels, wrong = [], [], []
    for x, y in loader:
        p = model(x.to(device)).argmax(1).cpu()
        preds.append(p)
        labels.append(y)
        for i in torch.nonzero(p != y).flatten().tolist():
            if len(wrong) < max_wrong:
                wrong.append((x[i], int(y[i]), int(p[i])))
    return torch.cat(preds).numpy(), torch.cat(labels).numpy(), wrong
