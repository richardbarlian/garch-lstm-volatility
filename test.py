import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import stats
from utils import get_lagged, get_device
from model import ProbLSTM
import os


def generate_brownian_series(returns, drift=None, n_simulations=1):
    # generate synthetic gbm series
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
    # generate permuted series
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
    # reconstruct feature matrix from synthetic returns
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
    # evaluate model on multiple synthetic series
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
    # perform aronson mcp test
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
        print(f"\n{method.upper()} Test Results:")
        print(f"  Real MAE:       {real_mae:.6f}")
        print(
            f"  Synthetic MAE:  {np.mean(synthetic_maes):.6f} ± {np.std(synthetic_maes):.6f}"
        )
        print(f"  P-value:        {p_value:.4f}", end="")

        if p_value < 0.05:
            print("  ✓ Significant")
        elif p_value < 0.10:
            print("  ~ Marginal")
        else:
            print("  ✗ Not significant")

    return p_value, synthetic_maes


# rolling-window mcp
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
    # run rolling window aronson tests
    real_maes, perm_pvals, brown_pvals = [], [], []
    n_windows = len(range(0, len(df) - window_size, step_size))

    print(f"\nRolling Window MCP ({n_windows} windows)")
    total_iterations = n_windows * n_permutations * 2  # 2 methods

    with tqdm(total=total_iterations, desc="Progress") as pbar:
        for start in range(0, len(df) - window_size, step_size):
            end = start + window_size
            df_window = df.iloc[start:end].copy()
            y_true = df_window["Next_10_Days_Volatility"].to_numpy().reshape(-1, 1)
            X_window = df_window[feature_cols].to_numpy()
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

    print(f"\nRolling Window Summary:")
    print(
        f"  Permutation tests significant: {sum(p < 0.05 for p in perm_pvals)}/{len(perm_pvals)}"
    )
    print(
        f"  Brownian tests significant:    {sum(p < 0.05 for p in brown_pvals)}/{len(brown_pvals)}"
    )

    return real_maes, perm_pvals, brown_pvals


# feature shuffle test
def feature_shuffle_test(model, df, feature_cols, scaler_X, scaler_y, device):
    # test feature importance by shuffling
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


# stress test t-distribution
def stress_test_t_dist(model, df, feature_cols, scaler_X, scaler_y, device, df_t=3):
    # generate heavy-tailed returns for stress testing
    returns = df["Log_Returns"].dropna().values
    synthetic_returns = np.random.standard_t(df_t, size=(len(returns),))
    synthetic_returns *= returns.std() / np.std(synthetic_returns)
    mae = evaluate_model_on_synthetic(
        model, df, [synthetic_returns], feature_cols, scaler_X, scaler_y, device
    )[0]["mae"]
    return mae


# calibration over time
def calibration_over_time(model, X_seq, y_seq, sigma_pred, window=50):
    # fraction of errors within 1 and 2 sigma windows
    errors = y_seq.reshape(-1, 1) - model(X_seq)[0][..., 0].detach().cpu().numpy()
    calibration = []
    for i in range(0, len(errors) - window, window):
        e = errors[i : i + window]
        sigma_w = sigma_pred[i : i + window]
        calibration.append(
            (np.mean(np.abs(e) <= sigma_w), np.mean(np.abs(e) <= 2 * sigma_w))
        )
    return calibration


# diebold-mariano test
def diebold_mariano_test(e1, e2, h=1, alternative="two_sided"):
    # compare forecast accuracy of two models
    d = e1**2 - e2**2
    mean_d = np.mean(d)
    var_d = np.var(d, ddof=1)
    DM_stat = mean_d / np.sqrt(var_d / len(d))
    if alternative == "two_sided":
        p_val = 2 * (1 - stats.norm.cdf(abs(DM_stat)))
    elif alternative == "less":
        p_val = stats.norm.cdf(DM_stat)
    else:
        p_val = 1 - stats.norm.cdf(DM_stat)
    return DM_stat, p_val


if __name__ == "__main__":
    print("ARONSON'S MONTE CARLO PERMUTATION TEST")

    os.makedirs("test_images", exist_ok=True)

    device = get_device(print_device=False)
    model = ProbLSTM(
        input_size=330, hidden_size=64, num_layers=2, dropout=0.3, num_gaussians=1
    ).to(device)
    model.load_state_dict(torch.load("best_model.pt"))
    model.eval()

    df = pd.read_csv("dataset/processed.csv").drop(columns=["Date"], errors="ignore")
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
    scaler_X = StandardScaler().fit(X)
    scaler_y = StandardScaler().fit(y)

    real_test_mae = 0.001004

    # aronson mcp
    print(f"\nRunning MCP Tests (100 permutations each)")
    total_perms = 200  # 100 permute + 100 brownian
    with tqdm(total=total_perms, desc="Progress") as pbar:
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

    # print results together
    print(f"\nMCP Test Results:")
    print(f"  Real Test MAE: {real_test_mae:.6f}\n")

    print(f"  Permutation Test:")
    print(
        f"    Synthetic MAE: {np.mean(synth_maes_perm):.6f} ± {np.std(synth_maes_perm):.6f}"
    )
    print(f"    P-value:       {p_value_perm:.4f}", end="")
    if p_value_perm < 0.05:
        print(" ✓ Significant predictive power")
    elif p_value_perm < 0.10:
        print(" ~ Marginal predictive power")
    else:
        print(" ✗ No significant edge")

    print(f"\n  Brownian Test:")
    print(
        f"    Synthetic MAE: {np.mean(synth_maes_brown):.6f} ± {np.std(synth_maes_brown):.6f}"
    )
    print(f"    P-value:       {p_value_brown:.4f}", end="")
    if p_value_brown < 0.05:
        print(" ✓ Significant predictive power")
    elif p_value_brown < 0.10:
        print(" ~ Marginal predictive power")
    else:
        print(" ✗ No significant edge")

    # rolling window
    real_maes, perm_pvals, brown_pvals = rolling_window_mcp(
        model,
        df,
        feature_cols,
        device,
        window_size=500,
        step_size=50,
        n_permutations=50,
    )

    # plot rolling window results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    ax1.plot(perm_pvals, label="Permutation", alpha=0.7)
    ax1.plot(brown_pvals, label="Brownian", alpha=0.7)
    ax1.axhline(0.05, color="red", linestyle="--", linewidth=1, label="p=0.05")
    ax1.set_ylabel("P-value")
    ax1.set_title("Rolling Window P-values")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(real_maes, color="black", alpha=0.7)
    ax2.set_xlabel("Window")
    ax2.set_ylabel("Real MAE")
    ax2.set_title("Rolling Window MAE")
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("test_images/rolling_window.png", dpi=150, bbox_inches="tight")
    plt.close()

    # feature shuffle
    print(f"\nFeature Importance Test")
    feature_ratios = feature_shuffle_test(
        model, df, feature_cols, scaler_X, scaler_y, device
    )
    print(f"  Degradation ratios (shuffled MAE / baseline MAE):")
    sorted_features = sorted(feature_ratios.items(), key=lambda x: x[1], reverse=True)
    for feature, ratio in sorted_features:
        status = "⚠" if ratio > 1.2 else " "
        print(f"    {status} {feature:30s} {ratio:.3f}")

    # plot feature importance
    features, ratios = zip(*sorted_features)
    colors = ["red" if r > 1.2 else "gray" for r in ratios]
    plt.figure(figsize=(10, 6))
    plt.barh(features, ratios, color=colors, alpha=0.7)
    plt.axvline(1.0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Degradation Ratio")
    plt.title("Feature Importance (Shuffle Test)")
    plt.tight_layout()
    plt.savefig("test_images/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # stress test
    print(f"\nStress Test (t-distribution)")
    stress_mae = stress_test_t_dist(
        model, df, feature_cols, scaler_X, scaler_y, device, df_t=3
    )
    print(f"  MAE: {stress_mae:.6f}")

    # calibration over time
    print(f"\nCalibration Test")
    X_norm = scaler_X.transform(X)
    y_norm = scaler_y.transform(y)
    X_seq, y_seq = get_lagged(X_norm, y_norm, 30, flatten=True)
    X_seq, y_seq = get_lagged(X_seq, y_seq, 4, flatten=False)
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)
        mu, log_sigma, _ = model(X_tensor)
        sigma_pred = torch.exp(log_sigma)[..., 0].cpu().numpy()
    calibration = calibration_over_time(model, X_tensor, y_seq, sigma_pred, window=50)
    print(f"  Error coverage by window:")
    for i, (sigma1, sigma2) in enumerate(calibration[:5]):
        print(f"    Window {i+1}: {sigma1:.1%} within 1σ, {sigma2:.1%} within 2σ")

    print("Tests complete!")
