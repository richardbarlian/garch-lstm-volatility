import pandas as pd
import yfinance as yf
import numpy as np
from arch import arch_model
from tqdm import tqdm
from scipy.stats import kurtosis, skew
from hurst import compute_Hc
from utils import list_columns_to_dropna
from pathlib import Path

# config
START_DATE = "1990-06-11"
END_DATE = "2020-06-10"

# diverse stock selection across sectors
STOCKS = [
    "AAPL",  # tech
    "JPM",  # finance
    "JNJ",  # healthcare
    "XOM",  # energy
    "PG",  # consumer staples
    "TSLA",  # consumer discretionary
    "BA",  # industrials
    "DIS",  # entertainment
]


def calculate_technical_indicators(df):
    # rsi
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI14"] = 100 - (100 / (1 + rs))

    # sma and ema
    df["SMA14"] = df["Close"].rolling(window=14).mean()
    df["EMA14"] = df["Close"].ewm(span=14, adjust=False).mean()

    # macd
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_sl"] = ema12 - ema26
    df["MACD_h"] = df["MACD_sl"].ewm(span=9, adjust=False).mean()

    return df


def process_stock(ticker, start_date, end_date):
    print(f"\nProcessing: {ticker}")

    try:
        # download data
        print(f"  Downloading data for {ticker}...")
        raw_data = yf.download(
            ticker, start=start_date, end=end_date, auto_adjust=True, progress=False
        )

        if raw_data.empty or len(raw_data) < 200:
            print(f"  Insufficient data for {ticker}, skipping...")
            return None

        # handle multi-level columns if present
        if isinstance(raw_data.columns, pd.MultiIndex):
            raw_data.columns = raw_data.columns.droplevel(1)

        # prepare dataframe with required columns
        df = pd.DataFrame(
            {
                "Open": raw_data["Open"],
                "Close": raw_data["Close"],
                "High": raw_data["High"],
                "Low": raw_data["Low"],
                "Volume": raw_data["Volume"],
            },
            index=raw_data.index,
        )

        # calculate technical indicators
        df = calculate_technical_indicators(df)

        # forward-fill missing volume
        df["Volume"] = df["Volume"].ffill()

        # drop rows with missing open/close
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

        if len(df_garch) < 100:
            print(f"  Insufficient data after cleaning for {ticker}, skipping...")
            return None

        # fit GARCH(1,1)
        print(f"  Fitting GARCH model for {ticker}...")
        returns = df_garch["Log_Returns"] * 100
        garch_model = arch_model(returns, vol="GARCH", p=1, q=1, mean="Constant")
        res = garch_model.fit(disp="off")

        # rolling GARCH predictions
        rolling_window = 50
        rolling_predictions = []

        for i in tqdm(
            range(rolling_window, len(returns)), desc=f"  Rolling GARCH for {ticker}"
        ):
            subset = returns[:i]
            temp_model = arch_model(subset, vol="GARCH", p=1, q=1, mean="Constant")
            temp_res = temp_model.fit(disp="off")
            forecast = temp_res.forecast(horizon=1, reindex=False)
            rolling_predictions.append(np.sqrt(forecast.variance.values[-1, 0]))

        df_garch.loc[:, "GARCH_Rolling_Predictions"] = np.concatenate(
            [
                np.full(len(returns) - len(rolling_predictions), np.nan),
                rolling_predictions,
            ]
        )

        # advanced rolling features
        rolling_window = 10
        hurst_window = 100

        df_garch.loc[:, "Rolling_Skew"] = (
            df_garch["Log_Returns"]
            .rolling(rolling_window)
            .apply(lambda x: skew(x), raw=True)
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

        # rolling Hurst calculation
        print(f"  Calculating Hurst exponent for {ticker}...")
        df_garch.loc[:, "Hurst"] = rolling_hurst(
            df_garch["Log_Returns"].values, hurst_window
        )

        # define final feature set (keeping same format as original)
        final_columns = [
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
        key_features = [col for col in final_columns if col in df_garch.columns]
        df_final = list_columns_to_dropna(df_garch, key_features)

        # forward-fill any remaining NaNs
        df_final = df_final.ffill()

        # final safety check
        df_final = df_final.dropna()

        # verify clean dataset
        print(f"  {ticker} processed successfully")
        print(f"  Shape: {df_final.shape}")
        print(f"  Date range: {df_final.index.min()} to {df_final.index.max()}")

        return df_final

    except Exception as e:
        print(f"  Error processing {ticker}: {str(e)}")
        return None


def rolling_hurst(x, w):
    """calculate rolling Hurst exponent"""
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


def main():
    # create output directory
    output_dir = Path("dataset/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Multi-Stock Data Processing Pipeline")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Stocks to process: {', '.join(STOCKS)}")
    print(f"Output directory: {output_dir}")

    # process each stock
    successful = []
    failed = []

    for ticker in STOCKS:
        df_processed = process_stock(ticker, START_DATE, END_DATE)

        if df_processed is not None:
            # save to CSV with Date as a column (matching original format)
            output_path = output_dir / f"{ticker}_processed.csv"
            df_processed.to_csv(output_path)
            print(f"  Saved to: {output_path}")
            successful.append(ticker)
        else:
            failed.append(ticker)

    # summary
    print(f"Processing Complete")
    print(f"Successfully processed: {len(successful)} stocks")
    if successful:
        print(f"  {', '.join(successful)}")

    if failed:
        print(f"Failed to process: {len(failed)} stocks")
        print(f"  {', '.join(failed)}")

    print(f"Processed files saved to: {output_dir}/")
    print(f"Format: <TICKER>_processed.csv")


if __name__ == "__main__":
    main()
