import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.transforms import ToTensor
from torchvision import datasets
from torch.utils.data import DataLoader

training_data = datasets.MNIST(
    root='data',
    download=True,
    train=True,
    transform=ToTensor()
)

testing_data = datasets.MNIST(
    root='data',
    download=True,
    train=False,
    transform=ToTensor()
)

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(testing_data, batch_size=64, shuffle=False)

class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)
    
model = MNISTClassifier()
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

    print(f'Loss: {loss.item():2f}')


model.eval()

total = 0
correct = 0

with torch.no_grad():
    for img, labels in test_dataloader:
        output = model(img)
        _, predicted = torch.max(output.data, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

print(f'Accuracy: {(correct/total) * 100}')

print(f'Total: {total}')
print(f'Correct: {correct}')


#Output 

# Loss: 0.161023
# Loss: 0.045848
# Loss: 0.014359
# Loss: 0.001877
# Loss: 0.079123
# Accuracy: 97.22
# Total: 10000
# Correct: 9722