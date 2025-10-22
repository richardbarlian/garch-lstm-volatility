import plotly.graph_objects as go
import pandas as pd

df = pd.read_csv("dataset/processed.csv")
df["Date"] = pd.to_datetime(df["Date"])
df.set_index("Date", inplace=True)

# compute corr matrix
cor_matrix = df.corr().round(2)
cor_labels = cor_matrix.columns

# create figure
fig = go.Figure()

# trace 0: close price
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

# trace 1: volatility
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

# trace 2: correlation matrix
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
            {"visible": [True, False, False]},
            {
                "title": "S&P 500 Close Price",
                "xaxis": {"title": "Date", "showgrid": True, "type": "date"},
                "yaxis": {"title": "Price (USD)", "showgrid": True},
            },
        ],
    ),
    dict(
        label="Volatility",
        method="update",
        args=[
            {"visible": [False, True, False]},
            {
                "title": "10-Day Forward Looking Volatility",
                "xaxis": {"title": "Date", "showgrid": True, "type": "date"},
                "yaxis": {"title": "Volatility", "showgrid": True},
            },
        ],
    ),
    dict(
        label="Correlation Matrix",
        method="update",
        args=[
            {"visible": [False, False, True]},
            {
                "title": "Pearson Correlation Matrix",
                "xaxis": {"title": "", "tickangle": -45},
                "yaxis": {"title": "", "autorange": "reversed"},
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
    title={
        "text": "S&P 500 Interactive Dashboard",
        "font": {"size": 22, "family": "Arial, sans-serif"},
        "x": 0.5,
        "xanchor": "center",
    },
    height=700,
    width=900,
    margin=dict(t=130, b=120, l=80, r=80),
    hovermode="x unified",
)

# x-axis & y-axis styling
fig.update_xaxes(showline=True, linewidth=1, linecolor="black", mirror=True)
fig.update_yaxes(showline=True, linewidth=1, linecolor="black", mirror=True)

# show figure
fig.show()
