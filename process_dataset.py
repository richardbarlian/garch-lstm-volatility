import pandas as pd
import yfinance as yf
import numpy as np
from arch import arch_model
from tqdm import tqdm
from utils import list_columns_to_dropna

# load raw dataset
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

# fetch sp500 volume
panel_data = yf.download(
    "^GSPC", start="1990-06-11", end="2020-06-10", auto_adjust=True
)
df["Volume"] = panel_data["Volume"]

# drop missing open/close
df = list_columns_to_dropna(df, ["Open", "Close"])

# compute features
df["Log_Returns"] = np.log(df.Close) - np.log(df.Close.shift(1))
df["Log_Trading_Range"] = np.log(df.High) - np.log(df.Low)
df["Log_Volume_Change"] = np.log(df.Volume) - np.log(df.Volume.shift(1))
df["Previous_10_Day_Volatility"] = df["Log_Returns"].rolling(10).std()
df["Previous_30_Day_Volatility"] = df["Log_Returns"].rolling(30).std()
df["Next_10_Days_Volatility"] = (
    df["Log_Returns"].iloc[::-1].rolling(10).std().iloc[::-1]
)
df.dropna(inplace=True)

# fit full garch(1,1)
returns = df["Log_Returns"] * 100
garch_model = arch_model(returns, vol="GARCH", p=1, q=1, mean="Constant")
res = garch_model.fit(disp="off")
print(res.summary())

# rolling garch predictions
rolling_window = 50
rolling_predictions = []
for i in tqdm(range(rolling_window, len(returns)), desc="Calculating rolling GARCH"):
    subset = returns[:i]
    temp_model = arch_model(subset, vol="GARCH", p=1, q=1, mean="Constant")
    temp_res = temp_model.fit(disp="off")
    forecast = temp_res.forecast(horizon=1, reindex=False)
    rolling_predictions.append(np.sqrt(forecast.variance.values[-1, 0]))

df["GARCH_rolling_predictions"] = np.concatenate(
    [np.full(len(returns) - len(rolling_predictions), np.nan), rolling_predictions]
)
df["GARCH_rolling_predictions"] = df["GARCH_rolling_predictions"].fillna(0)

# forward-looking garch predictions
forward_steps = 1500
forecast = res.forecast(horizon=forward_steps, reindex=False)
forward_vol = np.sqrt(forecast.variance.values[-1])
future_dates = pd.date_range(
    start=df.index[-1] + pd.Timedelta(days=1), periods=forward_steps
)
future_df = pd.DataFrame(
    {"Date": future_dates, "GARCH_forward_looking_predictions": forward_vol}
)
future_df["GARCH_forward_looking_predictions"] = future_df[
    "GARCH_forward_looking_predictions"
].fillna(0)

# select columns for lstm
columns_for_lstm = [
    "Open",
    "Log_Returns",
    "Previous_10_Day_Volatility",
    "Next_10_Days_Volatility",
    "Previous_30_Day_Volatility",
]
df = list_columns_to_dropna(df, columns_for_lstm)

# export final dataframe
df.to_csv("dataset/processed.csv")
print("processed full dataset with rolling garch predictions")
