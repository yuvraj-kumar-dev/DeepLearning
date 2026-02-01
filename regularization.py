from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torch

train_data = datasets.FashionMNIST(
    root='data',
    download=True,
    train=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root='data',
    download=True,
    train=False,
    transform=ToTensor()
)

train_dataloader = DataLoader(train_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=False)

class FMNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(784, 512),
            nn.BatchNorm1d(512),  # BatchNorm1d normalizes each of the 256 features across the batch
            nn.ReLU(),            # With BatchNorm → outputs are centered & scaled → next layer can learn reliably
            nn.Dropout(0.3),  # Dropout Regularization

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),  # Dropout Regularization

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)

model = FMNISTClassifier()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

train_losses = []
val_losses = []

epochs = 5

for epoch in range(epochs):

    
    model.train()
    train_loss = 0

    for img, labels in train_dataloader:

        outputs = model(img)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_dataloader)
    train_losses.append(avg_train_loss)


    
    model.eval()
    val_loss = 0
    total = 0
    correct = 0

    with torch.no_grad():
        for img, labels in test_dataloader:

            output = model(img)

            
            loss = criterion(output, labels)
            val_loss += loss.item()    

            _, predicted = torch.max(output, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_val_loss = val_loss / len(test_dataloader)
    val_losses.append(avg_val_loss)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {avg_train_loss:.4f}")
    print(f"Val Loss: {avg_val_loss:.4f}")
    print(f"Accuracy: {correct/total:.4f}")


model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for imgs, labels in test_dataloader:
        outputs = model(imgs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

from sklearn.metrics import classification_report
report = classification_report(all_labels, all_preds, target_names=[
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
])

print(report)


# Epoch 1
# Train Loss: 0.3154
# Val Loss: 0.3477
# Accuracy: 0.8749
# Epoch 2
# Train Loss: 0.3136
# Val Loss: 0.3304
# Accuracy: 0.8826
# Epoch 3
# Train Loss: 0.3062
# Val Loss: 0.3492
# Accuracy: 0.8750
# Epoch 4
# Train Loss: 0.3026
# Val Loss: 0.3356
# Accuracy: 0.8830
# Epoch 5
# Train Loss: 0.2962
# Val Loss: 0.3257
# Accuracy: 0.8832

# precision    recall  f1-score   support

#  T-shirt/top       0.84      0.84      0.84      1000
#      Trouser       1.00      0.97      0.98      1000
#     Pullover       0.81      0.78      0.79      1000
#        Dress       0.84      0.93      0.88      1000
#         Coat       0.74      0.85      0.79      1000
#       Sandal       0.97      0.97      0.97      1000
#        Shirt       0.77      0.61      0.68      1000
#      Sneaker       0.94      0.97      0.95      1000
#          Bag       0.97      0.98      0.97      1000
#   Ankle boot       0.97      0.95      0.96      1000

#     accuracy                           0.88     10000
#    macro avg       0.88      0.88      0.88     10000
# weighted avg       0.88      0.88      0.88     10000