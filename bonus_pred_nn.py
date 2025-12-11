import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

df = pd.read_csv('GradientDescent/emp_bonus.csv')

X = df[['Performance', 'Experience', 'Projects']].values
y = df[['Bonus']].values

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=12, test_size=0.2)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)


class BonusPred(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(3,1)
        )

    def forward(self, x):
        return self.network(x)
    

model = BonusPred()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.005)

epochs = 5000

for epoch in range(epochs):

    # 1) Forward Pass
    predictions = model(X_train_tensor)
    loss = criterion(predictions, y_train_tensor)

    # 2) Backward Pass
    optimizer.zero_grad()
    loss.backward()

    # 3) Update Weights
    optimizer.step()

    if (epoch+1)%100 == 0:
        print(f'Epoch: {epoch} Loss: {loss.item():2f}')


model.eval()

with torch.no_grad():
    test_pred = model(X_test_tensor)
    test_loss = criterion(test_pred, y_test_tensor)

print(f'Test Loss: {test_loss.item():2f}')

# Output
# Epoch: 99 Loss: 2.181425
# Epoch: 199 Loss: 1.519794
# Epoch: 299 Loss: 1.256657
# Epoch: 399 Loss: 1.085845
# Epoch: 499 Loss: 0.947571
# Epoch: 599 Loss: 0.828681
# Epoch: 699 Loss: 0.725045
# Epoch: 799 Loss: 0.634436
# Epoch: 899 Loss: 0.555159
# Epoch: 999 Loss: 0.485790
# Epoch: 1099 Loss: 0.425093
# Epoch: 1199 Loss: 0.371974
# Epoch: 1299 Loss: 0.325497
# Epoch: 1399 Loss: 0.284826
# Epoch: 1499 Loss: 0.249236
# Epoch: 1599 Loss: 0.218092
# Epoch: 1699 Loss: 0.190841
# Epoch: 1799 Loss: 0.166998
# Epoch: 1899 Loss: 0.146129
# Epoch: 1999 Loss: 0.127871
# Epoch: 2099 Loss: 0.111893
# Epoch: 2199 Loss: 0.097913
# Epoch: 2299 Loss: 0.085678
# Epoch: 2399 Loss: 0.074972
# Epoch: 2499 Loss: 0.065604
# Epoch: 2599 Loss: 0.057407
# Epoch: 2699 Loss: 0.050233
# Epoch: 2799 Loss: 0.043957
# Epoch: 2899 Loss: 0.038465
# Epoch: 2999 Loss: 0.033658
# Epoch: 3099 Loss: 0.029453
# Epoch: 3199 Loss: 0.025772
# Epoch: 3299 Loss: 0.022551
# Epoch: 3399 Loss: 0.019734
# Epoch: 3499 Loss: 0.017268
# Epoch: 3599 Loss: 0.015110
# Epoch: 3699 Loss: 0.013223
# Epoch: 3799 Loss: 0.011570
# Epoch: 3899 Loss: 0.010124
# Epoch: 3999 Loss: 0.008859
# Epoch: 4099 Loss: 0.007752
# Epoch: 4199 Loss: 0.006783
# Epoch: 4299 Loss: 0.005936
# Epoch: 4399 Loss: 0.005195
# Epoch: 4499 Loss: 0.004545
# Epoch: 4599 Loss: 0.003977
# Epoch: 4699 Loss: 0.003481
# Epoch: 4799 Loss: 0.003045
# Epoch: 4899 Loss: 0.002665
# Epoch: 4999 Loss: 0.002332
# Test Loss: 0.002964