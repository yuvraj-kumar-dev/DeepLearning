from torchvision import datasets
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader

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

import torch.nn as nn
import torch.optim as optim
import torch

# classes = train_data.classes
# classes

# ['T-shirt/top',
#  'Trouser',
#  'Pullover',
#  'Dress',
#  'Coat',
#  'Sandal',
#  'Shirt',
#  'Sneaker',
#  'Bag',
#  'Ankle boot']

class FMNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)
    
model = FMNISTClassifier()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

epoch = 5

for epochs in range(epoch):

    for img, labels in train_dataloader:

        #Forward Pass
        outputs = model(img)
        loss = criterion(outputs, labels)

        #Backward Pass
        optimizer.zero_grad()
        loss.backward()

        #Weight Updates
        optimizer.step()

    print(f'loss: {loss.item():2f}')

model.eval()

total = 0
correct = 0

with torch.no_grad():
    for img, labels in test_dataloader:
        output = model(img)
        _, predicted = torch.max(output.data, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

print(f'Accuracy: {correct/total}')

with torch.no_grad():
    pred_labels = []
    true_labels = []
    for img, labels in test_dataloader:
        output = model(img)
        _, predicted = torch.max(output.data, 1)
        
        pred_labels.extend(predicted.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

from sklearn.metrics import classification_report

report = classification_report(true_labels, pred_labels)
print(report)

# loss: 0.177859
# loss: 0.422532
# loss: 0.389051
# loss: 0.204571
# loss: 0.378923

# Accuracy: 0.8703

# precision    recall  f1-score   support

#            0       0.84      0.83      0.84      1000
#            1       0.99      0.97      0.98      1000
#            2       0.67      0.88      0.76      1000
#            3       0.86      0.91      0.88      1000
#            4       0.84      0.64      0.72      1000
#            5       0.97      0.95      0.96      1000
#            6       0.72      0.65      0.68      1000
#            7       0.92      0.96      0.94      1000
#            8       0.99      0.96      0.97      1000
#            9       0.96      0.94      0.95      1000

#     accuracy                           0.87     10000
#    macro avg       0.88      0.87      0.87     10000
# weighted avg       0.88      0.87      0.87     10000