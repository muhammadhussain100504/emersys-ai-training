import copy

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter, self.best_state = float("inf"), 0, None

    def step(self, val_loss, model):
        if val_loss < self.best - self.min_delta:
            self.best, self.counter = val_loss, 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
        return self.counter >= self.patience   # True = stop now

stopper = EarlyStopping(patience=5)
for epoch in range(100):
    train_one_epoch(model, train_loader, criterion, optimizer, device)
    va_loss, _ = evaluate(model, val_loader, criterion, device)
    if stopper.step(va_loss, model):
        print(f"Early stop at epoch {epoch+1}")
        break
model.load_state_dict(stopper.best_state)    # restore best weights