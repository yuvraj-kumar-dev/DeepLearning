# %%
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import WeightedRandomSampler
import torch
from torch.utils.data import DataLoader, TensorDataset

# %%
data = 'train.csv'
train_data = pd.read_csv(data)

label = {'Presence': 1, 'Absence': 0}
train_data['Heart Disease'] = train_data['Heart Disease'].map(label)

print(train_data['Heart Disease'].value_counts())

# %%
X = train_data.drop('Heart Disease', axis=1)
y = train_data['Heart Disease']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state = 42, test_size = 0.2)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

# %%
class_counts = np.bincount(y_train)
class_weights = 1. / class_counts

sample_weights = class_weights[y_train]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

dataset = TensorDataset(X_train_tensor, y_train_tensor)

loader = DataLoader(dataset, batch_size=1024, sampler=sampler)

# %%
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class heart_pred(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(14, 224),
            nn.BatchNorm1d(224), 
            nn.ReLU(),            
            nn.Dropout(0.3),  

            nn.Linear(224, 84),
            nn.BatchNorm1d(84),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(84, 42),
            nn.BatchNorm1d(42),
            nn.ReLU(),

            nn.Linear(42, 7),
            nn.BatchNorm1d(7),
            nn.ReLU(),

            nn.Linear(7,2)
           

        )


    def forward(self, x):
        return self.network(x)
    

model = heart_pred()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
epochs = 10


model.train()

for epoch in range(epochs):
    total_loss = 0
    
    for x, y in loader:
        preds = model(x)
        loss = criterion(preds, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1} Loss {total_loss: .4f}")


import joblib

torch.save(model.state_dict(), "heartnn.pth")
joblib.dump(scaler, "heartscaler.pkl")

# %%
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

test_loader = DataLoader(
    test_dataset,
    batch_size=1024,
    shuffle = False
)

# %%
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for x, y in test_loader:
        outputs = model(x)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

# %%
from sklearn.metrics import classification_report

result = classification_report(all_labels, all_preds)
print(result)

# %%
from sklearn.metrics import roc_auc_score

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for x, y in test_loader:
        outputs = model(x)
        preds = torch.softmax(outputs, dim=1)[:, 1]

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy().ravel())

all_labels = np.array(all_labels)
all_preds = np.array(all_preds)

print(roc_auc_score(all_labels, all_preds))


# %%
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

fpr, tpr, _ = roc_curve(all_labels, all_preds)
plt.plot(fpr, tpr)
plt.xlabel("False Positive rate")
plt.ylabel("True Positive rate")
plt.title("ROC Curve")
plt.show()


