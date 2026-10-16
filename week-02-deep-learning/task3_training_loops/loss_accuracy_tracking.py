import training_loop
import validation_testing_loop
from task2_pytorch_basics import datasets
from task2_pytorch_basics import tensors
import torch.nn as nn, torch.optim as optim
import matplotlib.pyplot as plt
# History save karne ke liye lists
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

num_epochs = 10
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(tensors.model.parameters(), lr=1e-3)
for epoch in range(num_epochs):
    # 1. Training epoch run karna aur loss/accuracy nikalna
    train_loss, train_acc = training_loop.train_one_epoch(tensors.model, datasets.train_loader, criterion, optimizer, tensors.device)
    
    # 2. Validation epoch run karna aur loss/accuracy nikalna
    val_loss, val_acc = validation_testing_loop.evaluate(tensors.model, datasets.val_loader, criterion, tensors.device)
    
    # 3. LOSS TRACKING: History mein values append karna
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    # Print progress
    print(f"Epoch [{epoch+1}/{num_epochs}] | "
          f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc*100:.2f}% | "
          f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc*100:.2f}%")


plt.plot(history['train_loss'], label='Training Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.title('Training and Validation Loss Tracking')
plt.show()