# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import torchvision
import numpy as np

# %% [markdown]
# ## LOAD DATASET

# %%
transform = transforms.Compose([
    transforms.Resize((128, 128)),    # Resize images to a fixed size
    transforms.RandomHorizontalFlip(),  # Randomly flip images horizontally
    transforms.RandomRotation(10),  # Randomly rotate images
    transforms.ToTensor(),  # Convert images to pytorch tensors
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) # Normalize to range [-1, 1]
])

dataset = datasets.ImageFolder(root='images', transform=transform)
len(dataset)

# %%
dataset.classes

# %%
train_size = int(len(dataset)*0.8)
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

len(train_dataset), len(test_dataset)

# %%
## Create DataLoaders

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# %%
for i, (images, labels) in enumerate(train_loader):
    print(images.shape)
    print(labels.shape)
    break

# %%
def imshow(img):
    img = img / 2 + 0.5 # Unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1,2,0)))
    plt.show()

imshow(torchvision.utils.make_grid(images[:8]))

# %%
labels[:8]

# %%
[ dataset.classes[i] for i in labels[:8]]

# %%
class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.network = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=(3,3), padding='same'),    # output (32, 128, 128)
            nn.ReLU(),
            nn.MaxPool2d(stride=(2,2), kernel_size=(2,2)),  # output (32, 64, 64)

            nn.Conv2d(32, 64, kernel_size=(3,3), padding='same'),   # output (64, 64, 64)
            nn.ReLU(),
            nn.MaxPool2d(stride=(2,2), kernel_size=(2,2)),  # output (64, 32, 32)

            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)

        )

    def forward(self, x):
        return self.network(x)

# %%
# Training Loop

def train_model(model, optimizer, criterion, train_loader, test_loader, num_epochs):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            # images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f'epoch [{epoch+1}/{num_epochs}], loss: {running_loss/len(train_loader):.4f}')

# %%
num_classes = len(dataset.classes)
model = CNN(num_classes=num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_model(model, optimizer, criterion, train_loader, test_loader, num_epochs=5)

# %%
def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'test accuracy: {100 * correct / total:.2f}')

test_model(model, test_loader)

# %%
model = models.efficientnet_b0(weights='DEFAULT')
model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_model(model, optimizer, criterion, train_loader, test_loader, num_epochs=5)
test_model(model, test_loader)

#Model evalution: Transfer Learning (EfficientNet_b0)
#Downloading: "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth" to C:\Users\yuvra/.cache\torch\hub\checkpoints\efficientnet_b0_rwightman-7f5810bc.pth
#100%|██████████| 20.5M/20.5M [00:15<00:00, 1.35MB/s]
#epoch [1/5], loss: 1.5039
#epoch [2/5], loss: 0.5631
#epoch [3/5], loss: 0.3375
#epoch [4/5], loss: 0.2747
#epoch [5/5], loss: 0.2447
#test accuracy: 87.64


