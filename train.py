import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader
from datetime import datetime
import random
import os
from pathlib import Path
import glob

from utils import get_device, get_lagged, calibration_check
from model import TimeSeriesDataset, ProbLSTM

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

        mu_norm = mu_test[..., 0].cpu().numpy().reshape(-1, 1)
        sigma_norm = sigma_test[..., 0].cpu().numpy().reshape(-1, 1)

        mu_denorm = scaler_y.inverse_transform(mu_norm)
        sigma_denorm = sigma_norm * scaler_y.scale_[0]
        y_denorm = scaler_y.inverse_transform(y_test.reshape(-1, 1))

    sigma_calibrated = sigma_denorm * 0.7 # reduce by 30%
    calibration_check(y_denorm, mu_denorm, sigma_calibrated)

    errors = np.abs(y_denorm - mu_denorm).flatten()
    z_scores = errors / sigma_denorm.flatten()

    print(f"\n  Mean absolute error: {errors.mean():.6f}")
    print(f"  Median absolute error: {np.median(errors):.6f}")
    print(f"  Mean sigma: {sigma_denorm.mean():.6f}")
    print(
        f"  Sigma/MAE ratio: {sigma_denorm.mean() / errors.mean():.3f} (target: ~1.0)"
    )
    print(f"  Fraction |z| < 1: {(np.abs(z_scores) < 1).mean():.3f} (target: ~0.68)")


def train_model(
    model,
    train_loader,
    test_loader,
    X_test,
    y_test,
    scaler_y,
    device,
    checkpoint_path,
    epochs=200,
    lr=1e-3,
    weight_decay=1e-5,
    patience=20,
    sigma_init_scale=0.3,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss = float("inf")
    steps_no_improve = 0

    print(f"  Training with sigma_init_scale={sigma_init_scale}\n")

    for epoch in range(1, epochs + 1):
        # NOTE: apply sigma scaling only in first 5 epochs
        sigma_scale = sigma_init_scale if epoch <= 5 else 1.0

        train_loss = train_epoch(model, train_loader, optimizer, device, sigma_scale)
        test_loss = validate(model, test_loader, device)
        scheduler.step()

        if test_loss < best_loss:
            best_loss = test_loss
            steps_no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(
                f"  Epoch {epoch:02d} | Train: {train_loss:.4f} | Test: {test_loss:.4f} [saved]"
            )
        else:
            steps_no_improve += 1
            print(
                f"  Epoch {epoch:02d} | Train: {train_loss:.4f} | Test: {test_loss:.4f} ({steps_no_improve})"
            )

            if steps_no_improve >= patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(checkpoint_path))
    evaluate_model(model, X_test, y_test, scaler_y, device)

    return best_loss


def train_single_stock(csv_path, device, ticker):
    print(f"\n\nTraining: {ticker}")

    set_seed(SEED)

    df = pd.read_csv(csv_path)
    df = df.drop(columns=["Date"], errors="ignore")

    # NOTE: exclude target and non-predictive features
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

    # temporal split - no shuffling to prevent leakage
    test_size = int(len(df) * 0.2)
    X_train, X_test = X[:-test_size], X[-test_size:]
    y_train, y_test = y[:-test_size], y[-test_size:]

    # fit scalers only on training data
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_test = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train)
    y_test = scaler_y.transform(y_test)

    # create sequences with lookback
    lookback, seq_depth = 30, 4
    X_train, y_train = get_lagged(X_train, y_train, lookback, flatten=True)
    X_test, y_test = get_lagged(X_test, y_test, lookback, flatten=True)
    X_train, y_train = get_lagged(X_train, y_train, seq_depth, flatten=False)
    X_test, y_test = get_lagged(X_test, y_test, seq_depth, flatten=False)

    print(f"  Train shape: {X_train.shape}, Test shape: {X_test.shape}")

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

    model = ProbLSTM(
        input_size=X_train.shape[2],
        hidden_size=64,
        num_layers=2,
        dropout=0.5,
        num_gaussians=1,
    ).to(device)

    ticker_checkpoint_dir = Path(f"checkpoints/{ticker}")
    ticker_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = ticker_checkpoint_dir / f"model_{timestamp}.pt"

    best_loss = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        X_test=X_test,
        y_test=y_test,
        scaler_y=scaler_y,
        device=device,
        checkpoint_path=checkpoint_path,
        epochs=200,
        sigma_init_scale=0.1,
        patience=20,
    )

    print(f"\n  {ticker} complete | best test loss: {best_loss:.4f}")
    print(f"  saved to: {checkpoint_path}")

    return best_loss


def main():
    device = get_device(print_device=True)

    processed_dir = Path("dataset/processed")
    csv_files = sorted(glob.glob(str(processed_dir / "*_processed.csv")))

    if not csv_files:
        print(f"Error: no processed csv files found in {processed_dir}")
        print("Run data processing script first")
        return

    print(f"\nMulti-Stock Training Pipeline")
    print(f"Found {len(csv_files)} stocks to train:")

    stocks_info = []
    for csv_path in csv_files:
        ticker = Path(csv_path).stem.replace("_processed", "")
        stocks_info.append((ticker, csv_path))
        print(f"  {ticker}")

    results = {}
    successful = []
    failed = []

    for ticker, csv_path in stocks_info:
        try:
            best_loss = train_single_stock(csv_path, device, ticker)
            results[ticker] = best_loss
            successful.append(ticker)
        except Exception as e:
            print(f"\nError training {ticker}: {str(e)}")
            failed.append(ticker)
            continue

    print(f"\n\nTraining complete")
    print("-" * 60)
    print(f"Successfully trained: {len(successful)} stocks\n")

    if successful:
        for ticker in successful:
            print(f"  {ticker}: {results[ticker]:.4f} (test loss)")

    if failed:
        print(f"\nFailed: {', '.join(failed)}")

    print(f"\nModels saved to: checkpoints/<ticker>/")


if __name__ == "__main__":
    main()
