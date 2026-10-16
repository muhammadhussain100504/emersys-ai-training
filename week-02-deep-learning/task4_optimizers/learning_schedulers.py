from torch.optim import lr_scheduler

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)        # x0.1 every 10 epochs
# scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)         # smooth cosine decay
# scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3)  # cut lr when val stalls

for epoch in range(30):
    train_one_epoch(model, train_loader, criterion, optimizer, device)
    va_loss, va_acc = evaluate(model, val_loader, criterion, device)
    scheduler.step()                 # for ReduceLROnPlateau use: scheduler.step(va_loss)
    print(epoch, optimizer.param_groups[0]["lr"])