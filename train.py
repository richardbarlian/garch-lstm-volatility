import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from model import SmartProbLSTM, TimeSeriesDataset
import torch
from torch.utils.data import DataLoader

from utils import get_device

debug = False  # set False to reduce logging

# load data
df = pd.read_csv("dataset/processed.csv")
df = df.drop(columns=["Date"], errors="ignore")

# select features (exclude target and raw ohlcv)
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

# split train/test (80/20) before normalization
test_fraction = 0.2
test_size = int(len(df) * test_fraction)
X_train, X_test = X[:-test_size], X[-test_size:]
y_train, y_test = y[:-test_size], y[-test_size:]

# normalize features
scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

# normalize target
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)

if debug:
    print(f"features: {list(feature_cols)}")
    print(f"x_train range: [{X_train.min():.2f}, {X_train.max():.2f}]")
    print(f"y_train range: [{y_train.min():.2f}, {y_train.max():.2f}]")


def get_lagged(x, y, t, flatten=False):
    # sliding window for time series
    n_samples, n_features = x.shape
    X_lagged = np.lib.stride_tricks.sliding_window_view(x, (t, n_features))[:, 0, :, :]
    X_lagged = X_lagged[:-1, :, :]
    y_lagged = y[: X_lagged.shape[0]]
    if flatten:
        X_lagged = X_lagged.reshape(X_lagged.shape[0], -1)
    return X_lagged, y_lagged


# create sequences
N, T = 30, 4  # lookback window and sequence depth
X_train, y_train = get_lagged(X_train, y_train, N, flatten=True)
X_test, y_test = get_lagged(X_test, y_test, N, flatten=True)
X_train, y_train = get_lagged(X_train, y_train, T, flatten=False)
X_test, y_test = get_lagged(X_test, y_test, T, flatten=False)

if debug:
    print("\nafter lagging:")
    print(f"x_train: {X_train.shape}, x_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}\n")


def mdn_loss(y_true, mu, log_var, pi, eps=1e-6):
    # mixture of gaussians nll
    y_true = y_true.unsqueeze(-1)
    var = torch.exp(log_var)
    prob = (1.0 / torch.sqrt(2 * torch.pi * var)) * torch.exp(
        -0.5 * ((y_true - mu) ** 2) / var
    )
    weighted_prob = prob * pi
    nll = -torch.log(weighted_prob.sum(dim=-1) + eps)
    return nll.mean()


def calibration_check(y_true, mu, sigma, n_sigmas=[1, 2, 3]):
    # fraction of true values within n sigma of predicted mean
    y_true = y_true.flatten()
    mu = mu.flatten()
    sigma = sigma.flatten()
    print("\nCalibration on test set:")
    for n in n_sigmas:
        frac = ((y_true >= mu - n * sigma) & (y_true <= mu + n * sigma)).mean()
        print(f"Fraction within {n}σ: {frac:.3f}")


def train_prob_lstm(
    model,
    train_loader,
    test_loader,
    scaler_y,
    device,
    epochs=20,
    lr=5e-4,
    weight_decay=1e-4,
    patience=10,
):
    best_loss = float("inf")
    steps_without_improvement = 0

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            mu, log_var, pi = model(xb)
            sigma = torch.clamp(torch.exp(0.5 * log_var), min=1e-3, max=0.3)
            loss = mdn_loss(yb, mu, log_var, pi) + 0.1 * torch.mean(1.0 / sigma)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

            if debug and batch_idx == 0:
                pred_error = mu[..., 0] - yb
                print(f"\n=== train batch 0, epoch {epoch} ===")
                print(f"xb shape: {xb.shape}, yb shape: {yb.shape}")
                print(f"mu mean/std: {mu.mean().item():.4f}/{mu.std().item():.4f}")
                print(
                    f"sigma mean/std: {sigma.mean().item():.4f}/{sigma.std().item():.4f}"
                )
                print(
                    f"pred error mean/std (first mixture): {pred_error.mean().item():.4f}/{pred_error.std().item():.4f}"
                )

        train_loss /= len(train_loader.dataset)

        # evaluation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                mu, log_var, pi = model(xb)
                sigma = torch.clamp(torch.exp(0.5 * log_var), min=1e-3, max=0.2)
                test_loss += mdn_loss(yb, mu, log_var, pi).item() * xb.size(0)
        test_loss /= len(test_loader.dataset)

        if test_loss < best_loss:
            best_loss = test_loss
            steps_without_improvement = 0
            print(
                f"Epoch {epoch:02d} | Train NLL: {train_loss:.6f} | Test NLL: {test_loss:.6f} (New best)"
            )
        else:
            steps_without_improvement += 1
            print(
                f"Epoch {epoch:02d} | Train NLL: {train_loss:.6f} | Test NLL: {test_loss:.6f} "
                f"(Steps without improvement: {steps_without_improvement})"
            )
            if steps_without_improvement >= patience:
                print(f"Early stopping hit: patience={patience}")
                break

    # sample predictions on full test set
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        mu_test, log_var_test, pi_test = model(X_test_tensor)
        sigma_test = torch.clamp(torch.exp(0.5 * log_var_test), min=1e-3, max=0.2)

        # first mixture only
        mu_test_1 = mu_test[..., 0].reshape(-1, 1).cpu().numpy()
        sigma_test_1 = sigma_test[..., 0].reshape(-1, 1).cpu().numpy()

        # inverse scale target and predictions
        mu_test_denorm = scaler_y.inverse_transform(mu_test_1)
        sigma_test_denorm = sigma_test_1 * scaler_y.scale_[0]
        y_test_denorm = scaler_y.inverse_transform(y_test.reshape(-1, 1))

    calibration_check(y_test_denorm, mu_test_denorm, sigma_test_denorm)


# --- usage ---
device = get_device(print_device=True)
train_dataset = TimeSeriesDataset(X_train, y_train)
test_dataset = TimeSeriesDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
model = SmartProbLSTM(input_size=X_train.shape[2], hidden_size=64, num_layers=1).to(
    device
)
train_prob_lstm(model, train_loader, test_loader, scaler_y, device, epochs=100)
