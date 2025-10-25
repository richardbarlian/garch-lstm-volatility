import torch
import numpy as np


def get_lagged(x, y, t, flatten=False):
    n_samples, n_features = x.shape
    X_lagged = np.lib.stride_tricks.sliding_window_view(x, (t, n_features))[:, 0, :, :]
    X_lagged = X_lagged[:-1, :, :]
    y_lagged = y[: X_lagged.shape[0]]
    if flatten:
        X_lagged = X_lagged.reshape(X_lagged.shape[0], -1)
    return X_lagged, y_lagged


def list_columns_to_dropna(df, column_list):
    for column in column_list:
        df = df[df[column].notna()]
    return df


def get_device(print_device: bool):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if print_device:
        print(f"Device: {device}")
    return device


def calibration_check(y_true, mu, sigma, n_sigmas=[1, 2, 3]):
    y_true = y_true.flatten()
    mu = mu.flatten()
    sigma = sigma.flatten()
    print("\nCalibration on test set:")
    for n in n_sigmas:
        frac = ((y_true >= mu - n * sigma) & (y_true <= mu + n * sigma)).mean()
        expected = 0.6827 if n == 1 else (0.9545 if n == 2 else 0.9973)
        print(f"  {n}σ: {frac:.3f} (expected ~{expected:.3f})")
