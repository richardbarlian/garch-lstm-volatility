import plotly.graph_objects as go
import pandas as pd

# load dataset
df = pd.read_csv("dataset/processed/AAPL_processed.csv")
df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

# compute correlation matrix
cor_matrix = df.corr().round(2)
cor_labels = cor_matrix.columns

# create figure
fig = go.Figure()

# trace 0: Close price
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Close"],
        name="S&P 500 Close",
        mode="lines",
        line=dict(color="#1f77b4", width=3),
        visible=True,
        hovertemplate="<b>Close Price</b><br>Value: $%{y:,.2f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 1: Next 10-Day Volatility
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Next_10_Days_Volatility"],
        name="10-Day Volatility",
        mode="lines",
        line=dict(color="#d62728", width=3),
        visible=False,
        hovertemplate="<b>Volatility</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 2: GARCH Rolling Predictions
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["GARCH_Rolling_Predictions"],
        name="GARCH Rolling Predictions",
        mode="lines",
        line=dict(color="#2ca02c", width=3),
        visible=False,
        hovertemplate="<b>GARCH Volatility</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 3: Rolling Skew
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Rolling_Skew"],
        name="Rolling Skew",
        mode="lines",
        line=dict(color="#ff7f0e", width=3),
        visible=False,
        hovertemplate="<b>Rolling Skew</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 4: Rolling Kurtosis
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Rolling_Kurtosis"],
        name="Rolling Kurtosis",
        mode="lines",
        line=dict(color="#9467bd", width=3),
        visible=False,
        hovertemplate="<b>Rolling Kurtosis</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 5: EWMA Volatility
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["EWMA_Volatility"],
        name="EWMA Volatility",
        mode="lines",
        line=dict(color="#8c564b", width=3),
        visible=False,
        hovertemplate="<b>EWMA Volatility</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 6: Cumulative Return
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Cumulative_Return"],
        name="Cumulative Return",
        mode="lines",
        line=dict(color="#e377c2", width=3),
        visible=False,
        hovertemplate="<b>Cumulative Return</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 7: Hurst
fig.add_trace(
    go.Scatter(
        x=df.index,
        y=df["Hurst"],
        name="Hurst Exponent",
        mode="lines",
        line=dict(color="#7f7f7f", width=3),
        visible=False,
        hovertemplate="<b>Hurst Exponent</b><br>Value: %{y:.4f}<br>Date: %{x|%Y-%m-%d}<extra></extra>",
    )
)

# trace 8: correlation matrix heatmap
fig.add_trace(
    go.Heatmap(
        z=cor_matrix.values,
        x=cor_labels,
        y=cor_labels,
        colorscale="Reds",
        zmin=-1,
        zmax=1,
        text=cor_matrix.values,
        texttemplate="%{text}",
        textfont={"size": 10, "color": "black"},
        visible=False,
        colorbar=dict(title="Correlation", thickness=15),
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.2f}<extra></extra>",
    )
)

# buttons
buttons = [
    dict(
        label="Close Price",
        method="update",
        args=[
            {"visible": [True] + [False] * 8},
            {
                "title": "S&P 500 Close Price",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Price (USD)"},
            },
        ],
    ),
    dict(
        label="10-Day Volatility",
        method="update",
        args=[
            {"visible": [False, True] + [False] * 7},
            {
                "title": "Next 10-Day Volatility",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Volatility"},
            },
        ],
    ),
    dict(
        label="GARCH Volatility",
        method="update",
        args=[
            {"visible": [False, False, True] + [False] * 6},
            {
                "title": "GARCH Rolling Predictions",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Volatility"},
            },
        ],
    ),
    dict(
        label="Rolling Skew",
        method="update",
        args=[
            {"visible": [False] * 3 + [True] + [False] * 4},
            {
                "title": "Rolling Skew",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Skew"},
            },
        ],
    ),
    dict(
        label="Rolling Kurtosis",
        method="update",
        args=[
            {"visible": [False] * 4 + [True] + [False] * 3},
            {
                "title": "Rolling Kurtosis",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Kurtosis"},
            },
        ],
    ),
    dict(
        label="EWMA Volatility",
        method="update",
        args=[
            {"visible": [False] * 5 + [True] + [False] * 2},
            {
                "title": "EWMA Volatility",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Volatility"},
            },
        ],
    ),
    dict(
        label="Cumulative Return",
        method="update",
        args=[
            {"visible": [False] * 6 + [True] + [False]},
            {
                "title": "Cumulative Return",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Cumulative Return"},
            },
        ],
    ),
    dict(
        label="Hurst",
        method="update",
        args=[
            {"visible": [False] * 7 + [True] + [False]},
            {
                "title": "Hurst Exponent",
                "xaxis": {"title": "Date"},
                "yaxis": {"title": "Hurst"},
            },
        ],
    ),
    dict(
        label="Correlation Matrix",
        method="update",
        args=[
            {"visible": [False] * 8 + [True]},
            {
                "title": "Correlation Matrix",
                "xaxis": {"title": ""},
                "yaxis": {"autorange": "reversed"},
            },
        ],
    ),
]

# update layout
fig.update_layout(
    template="plotly_white",
    updatemenus=[
        dict(
            type="buttons",
            direction="right",
            buttons=buttons,
            showactive=True,
            x=0.5,
            y=1.12,
            xanchor="center",
            yanchor="top",
        )
    ],
    title={"text": "S&P 500 Interactive Dashboard", "font": {"size": 22}, "x": 0.5},
    height=700,
    width=1100,
    margin=dict(t=130, b=120, l=80, r=80),
    hovermode="x unified",
)

fig.update_xaxes(showline=True, linewidth=1, linecolor="black", mirror=True)
fig.update_yaxes(showline=True, linewidth=1, linecolor="black", mirror=True)

fig.show()
