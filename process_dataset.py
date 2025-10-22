import pandas as pd
import yfinance as yf
import numpy as np
from arch import arch_model
from tqdm import tqdm
from scipy.stats import kurtosis, skew
from hurst import compute_Hc
from utils import list_columns_to_dropna

# load and prepare raw data
df = pd.read_csv("dataset/raw.csv").transpose().reset_index()

new_columns = [
    "Date",
    "Open",
    "Close",
    "High",
    "Low",
    "Volume",
    "RSI14",
    "SMA14",
    "EMA14",
    "MACD_sl",
    "MACD_h",
]
df.columns = new_columns
df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
df.set_index("Date", inplace=True)

# fetch sp500 data
panel_data = yf.download(
    "^GSPC", start="1990-06-11", end="2020-06-10", auto_adjust=True
)
df["Volume"] = panel_data["Volume"]

# forward-fill missing volume
df["Volume"] = df["Volume"].ffill()

# drop missing open/close
df = list_columns_to_dropna(df, ["Open", "Close"])

# compute basic features
df["Log_Returns"] = np.log(df.Close) - np.log(df.Close.shift(1))
df["Log_Trading_Range"] = np.log(df.High) - np.log(df.Low)
df["Log_Volume_Change"] = np.log(df.Volume) - np.log(df.Volume.shift(1))
df["Previous_10_Day_Volatility"] = df["Log_Returns"].rolling(10).std()
df["Previous_30_Day_Volatility"] = df["Log_Returns"].rolling(30).std()
df["Next_10_Days_Volatility"] = (
    df["Log_Returns"].iloc[::-1].rolling(10).std().iloc[::-1]
)

# prepare for GARCH
df_garch = df.dropna(subset=["Log_Returns"]).copy()

# fit GARCH(1,1)
returns = df_garch["Log_Returns"] * 100
garch_model = arch_model(returns, vol="GARCH", p=1, q=1, mean="Constant")
res = garch_model.fit(disp="off")
print(res.summary())

# rolling GARCH predictions
rolling_window = 50
rolling_predictions = []

for i in tqdm(range(rolling_window, len(returns)), desc="Calculating rolling GARCH"):
    subset = returns[:i]
    temp_model = arch_model(subset, vol="GARCH", p=1, q=1, mean="Constant")
    temp_res = temp_model.fit(disp="off")
    forecast = temp_res.forecast(horizon=1, reindex=False)
    rolling_predictions.append(np.sqrt(forecast.variance.values[-1, 0]))

df_garch.loc[:, "GARCH_Rolling_Predictions"] = np.concatenate(
    [np.full(len(returns) - len(rolling_predictions), np.nan), rolling_predictions]
)

# advanced rolling features
rolling_window = 10
hurst_window = 100

df_garch.loc[:, "Rolling_Skew"] = (
    df_garch["Log_Returns"].rolling(rolling_window).apply(lambda x: skew(x), raw=True)
)
df_garch.loc[:, "Rolling_Kurtosis"] = (
    df_garch["Log_Returns"]
    .rolling(rolling_window)
    .apply(lambda x: kurtosis(x), raw=True)
)
df_garch.loc[:, "EWMA_Volatility"] = (
    df_garch["Log_Returns"].ewm(span=rolling_window).std()
)
df_garch.loc[:, "Cumulative_Return"] = (
    df_garch["Log_Returns"].rolling(rolling_window).sum()
)


# rolling hurst calculation
def rolling_hurst(x, w):
    hurst_list = []
    for i in range(len(x)):
        if i < w:
            hurst_list.append(np.nan)
            continue
        segment = x[i - w : i]
        if np.isnan(segment).any() or np.all(segment == segment[0]):
            hurst_list.append(np.nan)
        else:
            try:
                H, _, _ = compute_Hc(segment, kind="change")
                hurst_list.append(H)
            except Exception as e:
                hurst_list.append(np.nan)
    return hurst_list


df_garch.loc[:, "Hurst"] = rolling_hurst(df_garch["Log_Returns"].values, hurst_window)

# define final feature set
final_columns = [
    "Open",
    "Log_Returns",
    "Previous_10_Day_Volatility",
    "Previous_30_Day_Volatility",
    "Next_10_Days_Volatility",
    "Rolling_Skew",
    "Rolling_Kurtosis",
    "EWMA_Volatility",
    "Cumulative_Return",
    "Hurst",
    "GARCH_Rolling_Predictions",
]

# clean dataset: drop rows with NaNs in key features
df_final = list_columns_to_dropna(df_garch, final_columns)

# forward-fill any remaining NaNs
df_final = df_final.ffill()

# final safety check
df_final = df_final.dropna()

# verify clean dataset
print(f"\nFinal dataset shape: {df_final.shape}")
print(f"Date range: {df_final.index.min()} to {df_final.index.max()}")

# export dataset
df_final.to_csv("dataset/processed.csv")
print("\nSaved to dataset/processed.csv!")
