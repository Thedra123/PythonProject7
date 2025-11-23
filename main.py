import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


df = pd.read_excel("fraud_data.xls")
print(df.head())


X = df[["amount", "time_of_day", "location_distance", "is_international", "past_fraud_count"]].values
y = df["target"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


class FraudNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))
        return x


model = FraudNet()

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


epochs = 2000
for epoch in range(epochs):
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 400 == 0:
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss.item():.4f}")


with torch.no_grad():
    y_pred_test = model(X_test)
    y_pred_labels = (y_pred_test >= 0.5).float()
    acc = accuracy_score(y_test, y_pred_labels)
    print(f"Test Accuracy: {acc * 100:.2f}%")


new_transaction = torch.tensor([[1200, 2, 10, 1, 1]], dtype=torch.float32)
new_transaction = torch.tensor(scaler.transform(new_transaction), dtype=torch.float32)

with torch.no_grad():
    prob = model(new_transaction).item()
    print(f"Fraud probability for new transaction: {prob * 100:.2f}%")
