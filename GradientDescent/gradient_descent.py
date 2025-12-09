import torch
import pandas as pd

#Load Dataset
df = pd.read_csv('emp_bonus.csv')

#Convert to Tenor
performance = torch.tensor(df['Performance'], dtype=torch.float32)
experience = torch.tensor(df['Experience'], dtype=torch.float32)
projects = torch.tensor(df['Projects'], dtype=torch.float32)
bonus = torch.tensor(df['Bonus'], dtype=torch.float32)

#Initialize weights
w1 = torch.rand(1, requires_grad=True)
w2 = torch.rand(1, requires_grad=True)
w3 = torch.rand(1, requires_grad=True)
bias = torch.rand(1, requires_grad=True)

epochs = 1000
lr = 0.007

for epoch in range(epochs):
    predicted_bonus = w1*performance + w2*experience + w3*projects + bias
    loss = ((predicted_bonus-bonus)**2).mean()
    loss.backward()

    with torch.no_grad():
        w1 -= lr * w1.grad
        w2 -= lr * w2.grad
        w3 -= lr * w3.grad
        bias -= lr * bias.grad

    w1.grad.zero_()
    w2.grad.zero_()
    w3.grad.zero_()
    bias.grad.zero_()

    if epoch % 100 == 0:
        print(f'Epoch: {epoch}, Loss: {loss.item():0.2f}')


# Output
# Epoch: 0, Loss: 42922.99
# Epoch: 100, Loss: 2.12
# Epoch: 200, Loss: 1.32
# Epoch: 300, Loss: 1.06
# Epoch: 400, Loss: 0.86
# Epoch: 500, Loss: 0.71
# Epoch: 600, Loss: 0.58
# Epoch: 700, Loss: 0.48
# Epoch: 800, Loss: 0.40
# Epoch: 900, Loss: 0.33


print(w1.item(), w2.item(), w3.item(), bias.item())

#Predicted Weights
# 16.104116439819336 
# 8.743595123291016 
# 8.331310272216797 
# 5.091679573059082

#True Weights
# true_w1 = 16
# true_w2 = 9
# true_w3 = 8
# true_bias = 7