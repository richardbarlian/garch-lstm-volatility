import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import get_lagged, get_device
from model import ProbLSTM
import os
from pathlib import Path
import glob


def generate_brownian_series(returns, drift=None, n_simulations=1):
    if drift is None:
        drift = returns.mean()
    volatility = returns.std()
    n_periods = len(returns)
    synthetic_series = []
    for _ in range(n_simulations):
        shocks = np.random.normal(0, 1, n_periods)
        synthetic_series.append(drift + volatility * shocks)
    return np.array(synthetic_series)


def permute_returns(returns, n_permutations=1, block_size=1):
    n_periods = len(returns)
    permuted_series = []
    for _ in range(n_permutations):
        if block_size == 1:
            permuted_series.append(np.random.permutation(returns))
        else:
            n_blocks = n_periods // block_size
            blocks = returns[: n_blocks * block_size].reshape(n_blocks, block_size)
            perm_blocks = np.random.permutation(blocks)
            perm_returns = perm_blocks.flatten()
            if n_periods % block_size != 0:
                perm_returns = np.concatenate(
                    [perm_returns, returns[n_blocks * block_size :]]
                )
            permuted_series.append(perm_returns)
    return np.array(permuted_series)


def reconstruct_features(base_df, synthetic_returns):
    # NOTE: rebuild feature matrix from synthetic returns
    df_synth = base_df.copy()
    df_synth["Log_Returns"] = synthetic_returns
    df_synth["Previous_10_Day_Volatility"] = df_synth["Log_Returns"].rolling(10).std()
    df_synth["Previous_30_Day_Volatility"] = df_synth["Log_Returns"].rolling(30).std()
    df_synth["EWMA_Volatility"] = df_synth["Log_Returns"].ewm(span=10).std()
    df_synth["Cumulative_Return"] = df_synth["Log_Returns"].rolling(10).sum()
    df_synth["Next_10_Days_Volatility"] = (
        df_synth["Log_Returns"].iloc[::-1].rolling(10).std().iloc[::-1]
    )
    return df_synth.dropna()


def evaluate_model_on_synthetic(
    model,
    df_base,
    synthetic_returns_list,
    feature_cols,
    scaler_X,
    scaler_y,
    device,
    N=30,
    T=4,
    progress_bar=None,
):
    performances = []
    iterator = (
        synthetic_returns_list if progress_bar is None else synthetic_returns_list
    )

    for synth_returns in iterator:
        df_synth = reconstruct_features(df_base, synth_returns)
        X = df_synth[feature_cols].to_numpy()
        y = df_synth["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)
        X_norm = scaler_X.transform(X)
        y_norm = scaler_y.transform(y)
        X_seq, y_seq = get_lagged(X_norm, y_norm, N, flatten=True)
        X_seq, y_seq = get_lagged(X_seq, y_seq, T, flatten=False)

        if len(X_seq) < 10:
            continue

        model.eval()
        with torch.no_grad():
            X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)
            mu, log_sigma, _ = model(X_tensor)
            mu_denorm = scaler_y.inverse_transform(
                mu[..., 0].reshape(-1, 1).cpu().numpy()
            )
            y_denorm = scaler_y.inverse_transform(y_seq.reshape(-1, 1))
            mae = np.abs(y_denorm - mu_denorm).mean()
            rmse = np.sqrt(((y_denorm - mu_denorm) ** 2).mean())
            performances.append(
                {
                    "mae": mae,
                    "rmse": rmse,
                    "mean_pred": mu_denorm.mean(),
                    "std_pred": mu_denorm.std(),
                }
            )

        if progress_bar is not None:
            progress_bar.update(1)

    return performances


def aronson_mcp_test(
    model,
    df_original,
    feature_cols,
    scaler_X,
    scaler_y,
    device,
    real_mae,
    n_permutations=100,
    method="permute",
    progress_bar=None,
    verbose=True,
):
    returns = df_original["Log_Returns"].dropna().values

    if method == "brownian":
        synthetic_returns_list = generate_brownian_series(
            returns, n_simulations=n_permutations
        )
    elif method == "permute":
        synthetic_returns_list = permute_returns(returns, n_permutations=n_permutations)
    else:
        raise ValueError(f"unknown method: {method}")

    performances = evaluate_model_on_synthetic(
        model,
        df_original,
        synthetic_returns_list,
        feature_cols,
        scaler_X,
        scaler_y,
        device,
        progress_bar=progress_bar,
    )

    synthetic_maes = [p["mae"] for p in performances]
    n_better = sum(1 for mae in synthetic_maes if mae <= real_mae)
    p_value = n_better / len(synthetic_maes)

    if verbose:
        print(f"\n  {method} test:")
        print(
            f"    Synthetic MAE: {np.mean(synthetic_maes):.6f} +/- {np.std(synthetic_maes):.6f}"
        )
        print(f"    p-value: {p_value:.4f}", end="")
        if p_value < 0.05:
            print(" [significant]")
        elif p_value < 0.10:
            print(" [marginal]")
        else:
            print(" [not significant]")

    return p_value, synthetic_maes


def rolling_window_mcp(
    model,
    df,
    feature_cols,
    device,
    N=30,
    T=4,
    window_size=500,
    step_size=50,
    n_permutations=100,
):
    real_maes, perm_pvals, brown_pvals = [], [], []
    n_windows = len(range(0, len(df) - window_size, step_size))
    total_iterations = n_windows * n_permutations * 2

    with tqdm(total=total_iterations, desc="  Rolling window", leave=False) as pbar:
        for start in range(0, len(df) - window_size, step_size):
            end = start + window_size
            df_window = df.iloc[start:end].copy()
            y_true = df_window["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)
            X_window = df_window[feature_cols].to_numpy()

            # NOTE: fit new scalers for each window - this may cause local overfitting
            scaler_X_win = StandardScaler().fit(X_window)
            scaler_y_win = StandardScaler().fit(y_true)

            X_norm = scaler_X_win.transform(X_window)
            y_norm = scaler_y_win.transform(y_true)
            X_seq, y_seq = get_lagged(X_norm, y_norm, N, flatten=True)
            X_seq, y_seq = get_lagged(X_seq, y_seq, T, flatten=False)

            if len(X_seq) < 10:
                continue

            model.eval()
            with torch.no_grad():
                X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)
                mu, _, _ = model(X_tensor)
                mu_denorm = scaler_y_win.inverse_transform(
                    mu[..., 0].reshape(-1, 1).cpu().numpy()
                )
                y_denorm = scaler_y_win.inverse_transform(y_seq.reshape(-1, 1))
                real_mae = np.abs(y_denorm - mu_denorm).mean()
                real_maes.append(real_mae)

            p_perm, _ = aronson_mcp_test(
                model,
                df_window,
                feature_cols,
                scaler_X_win,
                scaler_y_win,
                device,
                real_mae,
                n_permutations=n_permutations,
                method="permute",
                progress_bar=pbar,
                verbose=False,
            )
            p_brown, _ = aronson_mcp_test(
                model,
                df_window,
                feature_cols,
                scaler_X_win,
                scaler_y_win,
                device,
                real_mae,
                n_permutations=n_permutations,
                method="brownian",
                progress_bar=pbar,
                verbose=False,
            )
            perm_pvals.append(p_perm)
            brown_pvals.append(p_brown)

    return real_maes, perm_pvals, brown_pvals


def feature_shuffle_test(model, df, feature_cols, scaler_X, scaler_y, device):
    baseline_mae = evaluate_model_on_synthetic(
        model, df, [df["Log_Returns"].values], feature_cols, scaler_X, scaler_y, device
    )[0]["mae"]

    results = {}
    for col in feature_cols:
        df_shuffled = df.copy()
        df_shuffled[col] = np.random.permutation(df_shuffled[col].values)
        mae_shuffled = evaluate_model_on_synthetic(
            model,
            df_shuffled,
            [df_shuffled["Log_Returns"].values],
            feature_cols,
            scaler_X,
            scaler_y,
            device,
        )[0]["mae"]
        results[col] = mae_shuffled / baseline_mae

    return results


def stress_test_t_dist(model, df, feature_cols, scaler_X, scaler_y, device, df_t=3):
    returns = df["Log_Returns"].dropna().values
    synthetic_returns = np.random.standard_t(df_t, size=(len(returns),))
    synthetic_returns *= returns.std() / np.std(synthetic_returns)
    mae = evaluate_model_on_synthetic(
        model, df, [synthetic_returns], feature_cols, scaler_X, scaler_y, device
    )[0]["mae"]
    return mae


def calculate_real_test_mae(model, df, feature_cols, device):
    # NOTE: use same temporal split as training - no data leakage
    X = df[feature_cols].to_numpy()
    y = df["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)

    test_size = int(len(df) * 0.2)
    X_train = X[:-test_size]
    X_test = X[-test_size:]
    y_train = y[:-test_size]
    y_test = y[-test_size:]

    # NOTE: fit scalers only on training data to match training procedure
    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)

    X_test_norm = scaler_X.transform(X_test)
    y_test_norm = scaler_y.transform(y_test)

    X_seq, y_seq = get_lagged(X_test_norm, y_test_norm, 30, flatten=True)
    X_seq, y_seq = get_lagged(X_seq, y_seq, 4, flatten=False)

    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)
        mu, _, _ = model(X_tensor)
        mu_denorm = scaler_y.inverse_transform(mu[..., 0].reshape(-1, 1).cpu().numpy())
        y_denorm = scaler_y.inverse_transform(y_seq.reshape(-1, 1))
        real_mae = np.abs(y_denorm - mu_denorm).mean()

    return real_mae


def test_single_stock(ticker, checkpoint_path, csv_path, device, output_dir):
    print(f"\n\nTesting: {ticker}")

    df = pd.read_csv(csv_path).drop(columns=["Date"], errors="ignore")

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

    # NOTE: fit scalers only on training data to prevent leakage
    test_size = int(len(df) * 0.2)
    X_train = X[:-test_size]
    y_train = y[:-test_size]

    scaler_X = StandardScaler().fit(X_train)
    scaler_y = StandardScaler().fit(y_train)

    model = ProbLSTM(
        input_size=X.shape[1] * 30,
        hidden_size=64,
        num_layers=2,
        dropout=0.5,
        num_gaussians=1,
    ).to(device)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    print("  Calculating test MAE...")
    real_test_mae = calculate_real_test_mae(model, df, feature_cols, device)
    print(f"  Real test MAE: {real_test_mae:.6f}")

    print("\n  Running MCP tests (100 permutations each)...")
    total_perms = 200
    with tqdm(total=total_perms, desc="  MCP progress", leave=False) as pbar:
        p_value_perm, synth_maes_perm = aronson_mcp_test(
            model,
            df,
            feature_cols,
            scaler_X,
            scaler_y,
            device,
            real_mae=real_test_mae,
            n_permutations=100,
            method="permute",
            progress_bar=pbar,
            verbose=False,
        )
        p_value_brown, synth_maes_brown = aronson_mcp_test(
            model,
            df,
            feature_cols,
            scaler_X,
            scaler_y,
            device,
            real_mae=real_test_mae,
            n_permutations=100,
            method="brownian",
            progress_bar=pbar,
            verbose=False,
        )

    print(f"\n  MCP results:")
    print(f"    Permutation:")
    print(
        f"      Synthetic MAE: {np.mean(synth_maes_perm):.6f} +/- {np.std(synth_maes_perm):.6f}"
    )
    print(f"      p-value: {p_value_perm:.4f}", end="")
    if p_value_perm < 0.05:
        print(" [significant]")
    elif p_value_perm < 0.10:
        print(" [marginal]")
    else:
        print(" [not significant]")

    print(f"    Brownian:")
    print(
        f"      Synthetic MAE: {np.mean(synth_maes_brown):.6f} +/- {np.std(synth_maes_brown):.6f}"
    )
    print(f"      p-value: {p_value_brown:.4f}", end="")
    if p_value_brown < 0.05:
        print(" [significant]")
    elif p_value_brown < 0.10:
        print(" [marginal]")
    else:
        print(" [not significant]")

    print("\n  Running rolling window MCP...")
    real_maes, perm_pvals, brown_pvals = rolling_window_mcp(
        model,
        df,
        feature_cols,
        device,
        window_size=500,
        step_size=50,
        n_permutations=50,
    )

    print(
        f"    Permutation significant: {sum(p < 0.05 for p in perm_pvals)}/{len(perm_pvals)}"
    )
    print(
        f"    Brownian significant: {sum(p < 0.05 for p in brown_pvals)}/{len(brown_pvals)}"
    )

    ticker_dir = output_dir / ticker
    ticker_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    ax1.plot(perm_pvals, label="permutation", alpha=0.7)
    ax1.plot(brown_pvals, label="brownian", alpha=0.7)
    ax1.axhline(0.05, color="red", linestyle="--", linewidth=1, label="p=0.05")
    ax1.set_ylabel("p-value")
    ax1.set_title(f"{ticker} - rolling window p-values")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(real_maes, color="black", alpha=0.7)
    ax2.set_xlabel("window")
    ax2.set_ylabel("real MAE")
    ax2.set_title(f"{ticker} - rolling window MAE")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ticker_dir / "rolling_window.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n  Running feature importance test...")
    feature_ratios = feature_shuffle_test(
        model, df, feature_cols, scaler_X, scaler_y, device
    )
    sorted_features = sorted(feature_ratios.items(), key=lambda x: x[1], reverse=True)

    print("    Top 5 features:")
    for feature, ratio in sorted_features[:5]:
        marker = "[critical]" if ratio > 1.2 else ""
        print(f"      {feature:30s} {ratio:.3f} {marker}")

    features, ratios = zip(*sorted_features)
    colors = ["red" if r > 1.2 else "gray" for r in ratios]
    plt.figure(figsize=(10, 6))
    plt.barh(features, ratios, color=colors, alpha=0.7)
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("degradation ratio")
    plt.title(f"{ticker} - feature importance (shuffle test)")
    plt.tight_layout()
    plt.savefig(ticker_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\n  Running stress test (t-distribution)...")
    stress_mae = stress_test_t_dist(
        model, df, feature_cols, scaler_X, scaler_y, device, df_t=3
    )
    print(f"    Stress MAE: {stress_mae:.6f}")

    results = {
        "ticker": ticker,
        "real_test_mae": real_test_mae,
        "perm_p_value": p_value_perm,
        "brown_p_value": p_value_brown,
        "perm_significant": p_value_perm < 0.05,
        "brown_significant": p_value_brown < 0.05,
        "rolling_perm_significant": sum(p < 0.05 for p in perm_pvals),
        "rolling_brown_significant": sum(p < 0.05 for p in brown_pvals),
        "stress_mae": stress_mae,
        "top_feature": sorted_features[0][0],
        "top_feature_ratio": sorted_features[0][1],
    }

    print(f"\n  {ticker} testing complete")
    return results


def main():
    print("Aronson's Monte Carlo Permutation test - multi-stock")

    device = get_device(print_device=True)
    output_dir = Path("test_images")
    output_dir.mkdir(exist_ok=True)

    checkpoint_dirs = sorted(glob.glob("checkpoints/*/"))

    if not checkpoint_dirs:
        print("\nError: no checkpoint directories found")
        print("Run training script first")
        return

    print(f"\nFound {len(checkpoint_dirs)} stocks with checkpoints:")

    stocks_info = []
    for checkpoint_dir in checkpoint_dirs:
        ticker = Path(checkpoint_dir).name

        checkpoint_files = sorted(glob.glob(os.path.join(checkpoint_dir, "model_*.pt")))
        if not checkpoint_files:
            print(f"Warning: no checkpoint files for {ticker}, skipping")
            continue

        checkpoint_path = checkpoint_files[-1]

        csv_path = f"dataset/processed/{ticker}_processed.csv"
        if not os.path.exists(csv_path):
            print(f"Warning: no processed data for {ticker}, skipping")
            continue

        stocks_info.append((ticker, checkpoint_path, csv_path))
        print(f"  {ticker}")

    if not stocks_info:
        print("\nError: no valid stock data + checkpoint pairs found")
        return

    all_results = []
    successful = []
    failed = []

    for ticker, checkpoint_path, csv_path in stocks_info:
        try:
            results = test_single_stock(
                ticker, checkpoint_path, csv_path, device, output_dir
            )
            all_results.append(results)
            successful.append(ticker)
        except Exception as e:
            print(f"\nError testing {ticker}: {str(e)}")
            import traceback

            traceback.print_exc()
            failed.append(ticker)
            continue

    print(f"\n\nTesting complete")

    if successful:
        print(f"Successfully tested: {len(successful)} stocks\n")

        print(
            f"{'ticker':<8} {'MAE':<10} {'perm-p':<10} {'brown-p':<10} {'stress':<10}"
        )
        print("-" * 60)
        for r in all_results:
            perm_sig = "[sig]" if r["perm_significant"] else ""
            brown_sig = "[sig]" if r["brown_significant"] else ""
            print(
                f"{r['ticker']:<8} {r['real_test_mae']:<10.6f} {r['perm_p_value']:<10.4f}{perm_sig:<5} {r['brown_p_value']:<10.4f}{brown_sig:<5} {r['stress_mae']:<10.6f}"
            )

        perm_sig_count = sum(r["perm_significant"] for r in all_results)
        brown_sig_count = sum(r["brown_significant"] for r in all_results)

        print(f"\nSignificant results (p < 0.05):")
        print(f"  Permutation: {perm_sig_count}/{len(all_results)} stocks")
        print(f"  Brownian: {brown_sig_count}/{len(all_results)} stocks")

    if failed:
        print(f"\nFailed: {', '.join(failed)}")

    print(f"\nTest results saved to: {output_dir}/")


if __name__ == "__main__":
    main()
