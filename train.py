import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from model import SimpleLSTM, TimeSeriesDataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# load data
df = pd.read_csv("dataset/processed.csv")
df = df.drop(columns=["Date"], errors="ignore")

# dynamically select features (exclude target and raw OHLCV)
feature_cols = df.columns.difference(
    [
        "Next_10_Days_Volatility",  # target
        "Low",
        "High",
        "Close",
        "Open",
        "Volume",  # raw price/volume
        "MACD_h",
        "MACD_sl",
        "RSI14",
        "SMA14",
        "EMA14",  # basic indicators
    ]
)

X = df[feature_cols].to_numpy()
y = df["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)

# split (80/20) - DO THIS BEFORE NORMALIZATION
test_fraction = 0.2
test_size = int(len(df) * test_fraction)
X_train, X_test = X[:-test_size], X[-test_size:]
y_train, y_test = y[:-test_size], y[-test_size:]

# normalize features (fit on train only to prevent leakage)
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

# normalize target
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)

print(f"Features: {list(feature_cols)}")
print(f"X_train range: [{X_train.min():.2f}, {X_train.max():.2f}]")
print(f"y_train range: [{y_train.min():.2f}, {y_train.max():.2f}]")


def get_lagged(x, y, t, flatten=False):
    """
    Vectorized lagging function.
    Produces sliding windows for time series.
    """
    n_samples, n_features = x.shape
    # sliding windows: (n_samples - t + 1, t, n_features)
    X_lagged = np.lib.stride_tricks.sliding_window_view(x, (t, n_features))
    X_lagged = X_lagged[:, 0, :, :]
    # match original behavior
    X_lagged = X_lagged[:-1, :, :]
    # align y
    y_lagged = y[: X_lagged.shape[0]]

    if flatten:
        X_lagged = X_lagged.reshape(X_lagged.shape[0], -1)

    return X_lagged, y_lagged


# create sequences
N = 30  # lookback window
T = 4  # sequence depth

X_train, y_train = get_lagged(X_train, y_train, N, flatten=True)
X_test, y_test = get_lagged(X_test, y_test, N, flatten=True)

X_train, y_train = get_lagged(X_train, y_train, T, flatten=False)
X_test, y_test = get_lagged(X_test, y_test, T, flatten=False)

print("\nAfter lagging:")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")

# TRAINING

# hyperparams
input_size = X_train.shape[2]  # 330 features
hidden_size = 64
num_layers = 1
batch_size = 64
lr = 1e-3
epochs = 20

# prepare dataloaders
train_dataset = TimeSeriesDataset(X_train, y_train)
test_dataset = TimeSeriesDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# init model, loss, optimizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleLSTM(input_size, hidden_size, num_layers).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# training loop
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(train_loader.dataset)

    # eval
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = criterion(out, yb)
            test_loss += loss.item() * xb.size(0)
    test_loss /= len(test_loader.dataset)

    print(
        f"Epoch {epoch:02d} | Train MSE: {train_loss:.6f} | Test MSE: {test_loss:.6f}"
    )

# example prediction
model.eval()
with torch.no_grad():
    sample_x = torch.tensor(X_test[:5], dtype=torch.float32).to(device)
    preds = model(sample_x)
    print("Predictions:", preds.cpu().numpy())
