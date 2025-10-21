import pandas as pd
import yfinance as yf
import numpy as np
import pandas as pd

from utils import list_columns_to_dropna

# load and transpose
df = pd.read_csv("dataset/raw.csv").transpose().reset_index()

# define new column names in order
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

# assign all at once
df.columns = new_columns

df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
df.set_index("Date", inplace=True)

start_date = "1990-06-11"
end_date = "2020-06-10"

# fetch S&P 500 (^GSPC) data using yfinance
panel_data = yf.download("^GSPC", start=start_date, end=end_date, auto_adjust=True)

# add volume column in the df
df["Volume"] = panel_data["Volume"]

column_list = ["Open", "Close"]

df = list_columns_to_dropna(df, column_list)

df["Log_Returns"] = np.log(df.Close) - np.log(df.Close.shift(1))
df["Log_Trading_Range"] = np.log(df.High) - np.log(df.Low)
df["Log_Volume_Change"] = np.log(df.Volume) - np.log(df.Volume.shift(1))
df["Previous_10_Day_Volatility"] = df["Log_Returns"].rolling(window=10).std()
df["Previous_30_Day_Volatility"] = df["Log_Returns"].rolling(window=30).std()
df["Next_10_Days_Volatility"] = (
    df["Log_Returns"].iloc[::-1].rolling(window=10).std().iloc[::-1]
)
df.dropna(inplace=True)
df.to_csv(r"dataset/processed.csv")

print("Succesfully processed and saved to dataset/processed.csv!")
