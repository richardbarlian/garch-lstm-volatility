# TODO: fix redundant features, make it less overconfident

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

from utils import get_device, get_lagged
from model import TimeSeriesDataset, ProbLSTM

debug = False


def nll_loss(y_true, mu, log_sigma, pi, beta=0.5):
    """
    Negative log-likelihood with:
    - Direct log_sigma (not log_var)
    - Beta-NLL for calibration (Seitzer et al. 2022)
    - Numerical stability
    """
    y_true = y_true.unsqueeze(-1)
    sigma = torch.exp(log_sigma)

    # gaussian NLL: 0.5 * [log(2pi) + 2*log(sigma) + ((y-mu)/sigma)^2]
    nll = 0.5 * (np.log(2 * np.pi) + 2 * log_sigma + ((y_true - mu) / sigma) ** 2)

    # beta-NLL: scale variance term for better calibration
    nll = 0.5 * (
        np.log(2 * np.pi) + 2 * beta * log_sigma + ((y_true - mu) / sigma) ** 2
    )

    # mixture weighting
    weighted_nll = nll * pi
    total_nll = -torch.log(torch.exp(-weighted_nll).sum(dim=-1) + 1e-8)

    return total_nll.mean()


def calibration_check(y_true, mu, sigma, n_sigmas=[1, 2, 3]):
    y_true = y_true.flatten()
    mu = mu.flatten()
    sigma = sigma.flatten()
    print("\nCalibration on test set:")
    for n in n_sigmas:
        frac = ((y_true >= mu - n * sigma) & (y_true <= mu + n * sigma)).mean()
        expected = 0.6827 if n == 1 else (0.9545 if n == 2 else 0.9973)
        print(f"  {n}σ: {frac:.3f} (expected ~{expected:.3f})")


# training
def train_lstm(
    model,
    train_loader,
    test_loader,
    scaler_y,
    device,
    epochs=100,
    lr=1e-3,
    weight_decay=1e-5,
    patience=15,
):
    best_loss = float("inf")
    steps_no_improve = 0

    # cosine annealing for better convergence
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0

        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            mu, log_sigma, pi = model(xb)

            # beta-NLL with moderate beta for calibration
            loss = nll_loss(yb, mu, log_sigma, pi, beta=0.5)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * xb.size(0)

            if debug and batch_idx == 0:
                sigma = torch.exp(log_sigma)
                print(f"\n=== Epoch {epoch}, Batch 0 ===")
                print(f"mu range: [{mu.min().item():.3f}, {mu.max().item():.3f}]")
                print(
                    f"sigma range: [{sigma.min().item():.3f}, {sigma.max().item():.3f}]"
                )

        train_loss /= len(train_loader.dataset)
        scheduler.step()

        # validation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                mu, log_sigma, pi = model(xb)
                test_loss += nll_loss(yb, mu, log_sigma, pi, beta=0.5).item() * xb.size(
                    0
                )

        test_loss /= len(test_loader.dataset)

        # early stopping logic
        if test_loss < best_loss:
            best_loss = test_loss
            steps_no_improve = 0
            torch.save(model.state_dict(), "best_model.pt")
            print(
                f"Epoch {epoch:02d} | Train: {train_loss:.4f} | Test: {test_loss:.4f} ★"
            )
        else:
            steps_no_improve += 1
            print(
                f"Epoch {epoch:02d} | Train: {train_loss:.4f} | Test: {test_loss:.4f} ({steps_no_improve})"
            )

            if steps_no_improve >= patience:
                print(f"\nEarly stop at epoch {epoch}")
                break

    # load best model and evaluate
    model.load_state_dict(torch.load("best_model.pt"))
    model.eval()

    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        mu_test, log_sigma_test, pi_test = model(X_test_tensor)
        sigma_test = torch.exp(log_sigma_test)

        # use first mixture component
        mu_1 = mu_test[..., 0].reshape(-1, 1).cpu().numpy()
        sigma_1 = sigma_test[..., 0].reshape(-1, 1).cpu().numpy()

        # denormalize
        mu_denorm = scaler_y.inverse_transform(mu_1)
        sigma_denorm = sigma_1 * scaler_y.scale_[0]
        y_denorm = scaler_y.inverse_transform(y_test.reshape(-1, 1))

    calibration_check(y_denorm, mu_denorm, sigma_denorm)

    # additional diagnostics
    errors = np.abs(y_denorm - mu_denorm).flatten()
    print(f"\nMean Absolute Error: {errors.mean():.6f}")
    print(f"Median Absolute Error: {np.median(errors):.6f}")
    print(f"Mean Sigma: {sigma_denorm.mean():.6f}")


# load data
df = pd.read_csv("dataset/processed.csv")
df = df.drop(columns=["Date"], errors="ignore")

feature_cols = df.columns.difference(
    [
        "Next_10_Days_Volatility",
        "Low",
        "High",
        "Close",
        "Open",
        "Volume",
        "MACD_h",
        "MACD_sl",
        "RSI14",
        "SMA14",
        "EMA14",
    ]
)

X = df[feature_cols].to_numpy()
y = df["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)

# split train/test (80/20) before normalization
test_fraction = 0.2
test_size = int(len(df) * test_fraction)
X_train, X_test = X[:-test_size], X[-test_size:]
y_train, y_test = y[:-test_size], y[-test_size:]

scaler_X = StandardScaler()
X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)


# create sequences
N, T = 30, 4  # lookback window and sequence depth
X_train, y_train = get_lagged(X_train, y_train, N, flatten=True)
X_test, y_test = get_lagged(X_test, y_test, N, flatten=True)
X_train, y_train = get_lagged(X_train, y_train, T, flatten=False)
X_test, y_test = get_lagged(X_test, y_test, T, flatten=False)

print(f"Train: {X_train.shape}, Test: {X_test.shape}\n")

# train
device = get_device(print_device=True)
train_dataset = TimeSeriesDataset(X_train, y_train)
test_dataset = TimeSeriesDataset(X_test, y_test)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)  # shuffle=True!
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = ProbLSTM(
    input_size=X_train.shape[2],
    hidden_size=64,
    num_layers=2,
    dropout=0.3,
    num_gaussians=1,
).to(device)

train_lstm(model, train_loader, test_loader, scaler_y, device, epochs=100)
