import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# PAGE CONFIG

st.set_page_config(page_title="Quant Dashboard", layout="wide")

st.title("📊 Quant Strategy Evaluation Platform")


# DATA (Replace with real data if available)

dates = pd.date_range(start="2020-01-01", periods=800)
prices = np.cumsum(np.random.randn(800)) + 100

data = pd.DataFrame({
    "Date": dates,
    "Close": prices
})
data.set_index("Date", inplace=True)


# RETURNS

data["Returns"] = data["Close"].pct_change()
returns = data["Returns"].dropna()


# STRATEGY (SMA)

data["SMA20"] = data["Close"].rolling(20).mean()
data["Signal"] = (data["Close"] > data["SMA20"]).astype(int)
data["Strategy_Returns"] = data["Signal"].shift(1) * data["Returns"]

strategy_returns = data["Strategy_Returns"].dropna()


# METRICS

def sharpe_ratio(r):
    return (r.mean() / r.std()) * np.sqrt(252)

def max_drawdown(r):
    cum = (1 + r).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    return dd.min()

def var_95(r):
    return np.percentile(r, 5)

sharpe = sharpe_ratio(returns)
strategy_sharpe = sharpe_ratio(strategy_returns)

mdd = max_drawdown(returns)
strategy_mdd = max_drawdown(strategy_returns)

var = var_95(returns)

# KPI SECTION (IMPRESSIVE PART)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Sharpe (Market)", round(sharpe, 2))
col2.metric("Sharpe (Strategy)", round(strategy_sharpe, 2))
col3.metric("Max Drawdown", round(mdd, 2))
col4.metric("VaR (95%)", round(var, 4))


# PRICE CHART

st.subheader("📈 Price Movement")
fig1 = px.line(data, y="Close")
st.plotly_chart(fig1, use_container_width=True)


# STRATEGY PERFORMANCE
st.subheader("📊 Strategy Performance")

cum_market = (1 + returns).cumprod()
cum_strategy = (1 + strategy_returns).cumprod()

fig2 = go.Figure()
fig2.add_trace(go.Scatter(y=cum_market, name="Market"))
fig2.add_trace(go.Scatter(y=cum_strategy, name="Strategy"))

st.plotly_chart(fig2, use_container_width=True)


# Draw Down
st.subheader("📉 Drawdown")

cum = (1 + returns).cumprod()
peak = cum.cummax()
drawdown = (cum - peak) / peak

fig3 = px.line(drawdown, title="Drawdown")
st.plotly_chart(fig3, use_container_width=True)


# CORRELATION

st.subheader("Correlation Heatmap")

corr = data[["Returns", "Strategy_Returns"]].corr()

fig4 = px.imshow(corr, text_auto=True, title="Correlation Matrix")
st.plotly_chart(fig4, use_container_width=True)


# REGIME ANALYSIS

st.subheader("📊 Regime Analysis")

data["Regime"] = np.where(
    data["Close"] > data["Close"].rolling(200).mean(),
    "Bull",
    "Bear"
)

regime_perf = data.groupby("Regime")["Returns"].mean()

fig5 = px.bar(regime_perf, title="Average Returns by Regime")
st.plotly_chart(fig5, use_container_width=True)


# ALERT SYSTEM

st.subheader("⚠️ Risk Alerts")

if mdd < -0.25:
    st.error("⚠️ High Drawdown Risk!")
else:
    st.success("Portfolio Risk is Stable")

if sharpe < 1:
    st.warning("Low Sharpe Ratio")
else:
    st.success("Good Risk-Adjusted Returns")

