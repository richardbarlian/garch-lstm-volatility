from arch import arch_model
import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np

# download close data
prices = yf.download(
    "AAPL", interval="1d", start="2025-09-21", end="2025-10-21", auto_adjust=True
)["Close"]

# compute log return
rets = np.log(prices / prices.shift(1)).dropna() * 100  # optional: scale to %

# fit GARCH(1, 1)
# vols = ["GARCH",
#         "ARCH",
#         "EGARCH",
#         "FIGARCH",
#         "APARCH",
#         "HARCH"]
model = arch_model(rets, vol="FIGARCH", mean="Constant", dist="normal")
res = model.fit(update_freq=5, disp="off")
print(res.summary())  # fitted alpha0, alpha1, beta1

# extract conditional volatility
vol = res.conditional_volatility

# plot returns + fitted volatility
# print(plt.style.available)
plt.style.use("Solarize_Light2")

fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(rets, color="blue", label="Return")
ax1.set_ylabel("Return", color="blue")
ax1.tick_params(axis="y", labelcolor="blue")

ax2 = ax1.twinx()
ax2.plot(vol, color="red", label="Volatility")
ax2.set_ylabel("Volatility", color="red")
ax2.tick_params(axis="y", labelcolor="red")

# ax3 = ax2.twinx()
# ax3.plot(prices, color="red", label="Stock Prices")
# ax3.set_ylabel("Stock Prices", color="red")
# ax3.tick_params(axis="y", labelcolor="red")

plt.title("AAPL Monthly Returns and Fitted GARCH(1,1) Volatility")
fig.tight_layout()
plt.show()
