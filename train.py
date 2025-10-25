import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader
from datetime import datetime
import random
import os

from utils import get_device, get_lagged, calibration_check
from model import TimeSeriesDataset, ProbLSTM

# for reproducibility
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def nll_loss(y_true, mu, log_sigma, pi):
    y_true = y_true.unsqueeze(-1)
    sigma = torch.exp(log_sigma)

    # Standard Gaussian NLL
    nll = 0.5 * (np.log(2 * np.pi) + 2 * log_sigma + ((y_true - mu) / sigma) ** 2)
    weighted_nll = nll * pi
    total_nll = -torch.log(torch.sum(torch.exp(-weighted_nll), dim=-1) + 1e-8)

    return total_nll.mean()


def train_epoch(model, loader, optimizer, device, sigma_scale=1.0):
    model.train()
    total_loss = 0.0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        mu, log_sigma, pi = model(xb)

        # Apply initialization scaling if needed
        if sigma_scale != 1.0:
            log_sigma = log_sigma + np.log(sigma_scale)

        loss = nll_loss(yb, mu, log_sigma, pi)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * xb.size(0)

    return total_loss / len(loader.dataset)


def validate(model, loader, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            mu, log_sigma, pi = model(xb)
            loss = nll_loss(yb, mu, log_sigma, pi)
            total_loss += loss.item() * xb.size(0)

    return total_loss / len(loader.dataset)


def evaluate_model(model, X_test, y_test, scaler_y, device):
    model.eval()

    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        mu_test, log_sigma_test, pi_test = model(X_test_tensor)
        sigma_test = torch.exp(log_sigma_test)

        # extract first mixture component
        mu_norm = mu_test[..., 0].cpu().numpy().reshape(-1, 1)
        sigma_norm = sigma_test[..., 0].cpu().numpy().reshape(-1, 1)

        # denormalize predictions
        mu_denorm = scaler_y.inverse_transform(mu_norm)
        sigma_denorm = sigma_norm * scaler_y.scale_[0]
        y_denorm = scaler_y.inverse_transform(y_test.reshape(-1, 1))

    # compute metrics
    sigma_calibrated = sigma_denorm * 0.7  # reduce by 30%
    calibration_check(y_denorm, mu_denorm, sigma_calibrated)

    errors = np.abs(y_denorm - mu_denorm).flatten()
    z_scores = errors / sigma_denorm.flatten()

    print(f"\nMean Absolute Error: {errors.mean():.6f}")
    print(f"Median Absolute Error: {np.median(errors):.6f}")
    print(f"Mean Sigma: {sigma_denorm.mean():.6f}")
    print(f"Sigma/MAE ratio: {sigma_denorm.mean() / errors.mean():.3f} (target: ~1.0)")
    print(f"Fraction |z| < 1: {(np.abs(z_scores) < 1).mean():.3f} (target: ~0.68)")


def train_model(
    model,
    train_loader,
    test_loader,
    X_test,
    y_test,
    scaler_y,
    device,
    epochs=200,
    lr=1e-3,
    weight_decay=1e-5,
    patience=20,
    sigma_init_scale=0.3,
):
    """
    Train probabilistic LSTM with early stopping.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = float("inf")
    steps_no_improve = 0
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = f"checkpoints/model_{timestamp}.pt"

    print(f"Training with sigma_init_scale={sigma_init_scale}\n")

    for epoch in range(1, epochs + 1):
        # apply sigma initialization scaling for first few epochs
        sigma_scale = sigma_init_scale if epoch <= 5 else 1.0

        train_loss = train_epoch(model, train_loader, optimizer, device, sigma_scale)
        test_loss = validate(model, test_loader, device)
        scheduler.step()

        # early stopping
        if test_loss < best_loss:
            best_loss = test_loss
            steps_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(
                f"Epoch {epoch:02d} | Train: {train_loss:.4f} | Test: {test_loss:.4f} ★"
            )
        else:
            steps_no_improve += 1
            print(
                f"Epoch {epoch:02d} | Train: {train_loss:.4f} | Test: {test_loss:.4f} ({steps_no_improve})"
            )

            if steps_no_improve >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    # load best model and evaluate
    model.load_state_dict(torch.load(checkpoint_path))
    evaluate_model(model, X_test, y_test, scaler_y, device)


def main():
    """Main training pipeline."""
    set_seed(SEED)

    # load and prepare data
    df = pd.read_csv("dataset/processed.csv")
    df = df.drop(columns=["Date"], errors="ignore")

    # feature selection
    excluded = [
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
    feature_cols = df.columns.difference(excluded)

    X = df[feature_cols].to_numpy()
    y = df["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)

    # train/test split
    test_size = int(len(df) * 0.2)
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    # normalize
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_test = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train)
    y_test = scaler_y.transform(y_test)

    # create sequences
    lookback, seq_depth = 30, 4
    X_train, y_train = get_lagged(X_train, y_train, lookback, flatten=True)
    X_test, y_test = get_lagged(X_test, y_test, lookback, flatten=True)
    X_train, y_train = get_lagged(X_train, y_train, seq_depth, flatten=False)
    X_test, y_test = get_lagged(X_test, y_test, seq_depth, flatten=False)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}\n")

    # setup
    device = get_device(print_device=True)

    def worker_init_fn(worker_id):
        np.random.seed(SEED + worker_id)
        random.seed(SEED + worker_id)

    train_loader = DataLoader(
        TimeSeriesDataset(X_train, y_train),
        batch_size=64,
        shuffle=True,
        worker_init_fn=worker_init_fn,
        generator=torch.Generator().manual_seed(SEED),
    )
    test_loader = DataLoader(
        TimeSeriesDataset(X_test, y_test), batch_size=64, shuffle=False
    )

    # init model
    model = ProbLSTM(
        input_size=X_train.shape[2],
        hidden_size=64,
        num_layers=2,
        dropout=0.5,
        num_gaussians=1,
    ).to(device)

    # train
    train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        X_test=X_test,
        y_test=y_test,
        scaler_y=scaler_y,
        device=device,
        epochs=200,
        sigma_init_scale=0.1,  # start with smaller sigmas
        patience=20,
    )


if __name__ == "__main__":
    main()
