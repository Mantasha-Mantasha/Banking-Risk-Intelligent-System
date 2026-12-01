from __future__ import annotations
import io, os, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from data_processing import load_default_data, load_uploaded_files, build_features, validate_dataset, FEATURES
from gnn_model import train_gcn, forecast_latest
from simulation import run_monte_carlo

st.set_page_config(page_title="Banking Risk Intelligence System", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# ---------- Theme system: explicit in-app mode so every component follows the same palette ----------
if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Light"
theme = st.session_state.app_theme
PALETTES = {
    "Light": {"bg":"#F5F8FC","panel":"#FFFFFF","sidebar":"#EDF2F9","text":"#14243A",
              "muted":"#52647A","border":"#D9E2EF","primary":"#2563EB","secondary":"#0F766E",
              "grid":"#E4EAF2","plot":"#FFFFFF","card":"#FFFFFF"},
    "Dark": {"bg":"#0B1220","panel":"#111C2E","sidebar":"#101A2B","text":"#E8EEF7",
             "muted":"#A8B6C9","border":"#29384D","primary":"#60A5FA","secondary":"#34D399",
             "grid":"#29384D","plot":"#111C2E","card":"#111C2E"},
}
P = PALETTES[theme]
st.markdown(f"""
<style>
:root {{
  color-scheme: {'light' if theme == 'Light' else 'dark'};
  --app-bg: {P['bg']};
  --app-panel: {P['panel']};
  --app-card: {P['card']};
  --app-sidebar: {P['sidebar']};
  --app-text: {P['text']};
  --app-muted: {P['muted']};
  --app-border: {P['border']};
  --app-primary: {P['primary']};
}}
html, body, [data-testid="stAppViewContainer"], .stApp {{
  background-color: var(--app-bg) !important;
  color: var(--app-text) !important;
}}
[data-testid="stHeader"] {{
  background-color: var(--app-bg) !important;
}}
[data-testid="stSidebar"] {{
  background-color: var(--app-sidebar) !important;
  border-right: 1px solid var(--app-border) !important;
}}
/* Scope text colors to actual text elements. Do not color every div/span:
   Streamlit uses nested divs for widgets and cards, and blanket rules can
   override their internal foreground/background combinations. */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
  color: var(--app-text) !important;
}}
.stApp [data-testid="stCaptionContainer"],
.stApp small,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
  color: var(--app-muted) !important;
}}
/* Metric cards */
[data-testid="stMetric"] {{
  background-color: var(--app-card) !important;
  border: 1px solid var(--app-border) !important;
  padding: 14px 16px !important;
  border-radius: 14px !important;
}}
[data-testid="stMetric"] label,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {{
  color: var(--app-muted) !important;
}}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div,
[data-testid="stMetricValue"] p {{
  color: var(--app-text) !important;
}}
/* Streamlit message boxes: style the alert surface and its nested content */
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] > p {{
  background: var(--app-panel) !important;
  color: var(--app-text) !important;
  border-color: var(--app-border) !important;
}}
[data-testid="stAlert"] {{
  border: 1px solid var(--app-border) !important;
  border-radius: 12px !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlert"] svg {{
  color: var(--app-text) !important;
  fill: currentColor;
}}
/* Containers, bordered cards, expanders and forms */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"],
[data-testid="stForm"] {{
  background-color: var(--app-panel) !important;
  border-color: var(--app-border) !important;
  border-radius: 12px !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] {{
  color: var(--app-text) !important;
}}
/* Inputs */
.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-baseweb="select"] > div {{
  background-color: var(--app-panel) !important;
  color: var(--app-text) !important;
  border-color: var(--app-border) !important;
}}
.stTextInput input::placeholder, .stNumberInput input::placeholder,
.stTextArea textarea::placeholder {{
  color: var(--app-muted) !important;
}}
[data-baseweb="select"] *, [data-baseweb="popover"] *,
[data-baseweb="menu"] * {{
  color: var(--app-text) !important;
}}
[data-baseweb="popover"], [data-baseweb="menu"] {{
  background-color: var(--app-panel) !important;
}}
/* Tabs, buttons, CSV download controls and upload controls */
[data-testid="stTabs"] button,
.stButton button, .stDownloadButton button,
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] small {{
  color: var(--app-text) !important;
}}
.stButton button, .stDownloadButton button,
[data-testid="stDownloadButton"] button {{
  background: var(--app-panel) !important;
  color: var(--app-text) !important;
  border: 1px solid var(--app-primary) !important;
  border-radius: 10px !important;
}}
.stButton button:hover, .stDownloadButton button:hover,
[data-testid="stDownloadButton"] button:hover {{
  background: var(--app-card) !important;
  color: var(--app-text) !important;
  border-color: var(--app-primary) !important;
}}
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {{
  background: var(--app-panel) !important;
  color: var(--app-text) !important;
  border-color: var(--app-border) !important;
}}
[data-testid="stFileUploader"] button {{
  background: var(--app-card) !important;
  color: var(--app-text) !important;
  border-color: var(--app-border) !important;
}}
/* Dataframe wrapper; Streamlit's embedded grid also receives a theme below */
[data-testid="stDataFrame"], [data-testid="stTable"],
[data-testid="stDataFrame"] > div {{
  background-color: var(--app-panel) !important;
  color: var(--app-text) !important;
  border-color: var(--app-border) !important;
}}
[data-testid="stPlotlyChart"] {{
  background-color: {P['plot']} !important;
  border: 1px solid var(--app-border) !important;
  border-radius: 14px !important;
  padding: 5px !important;
}}
hr {{ border-color: var(--app-border) !important; }}
.block-container {{
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
  max-width: 1500px;
}}
section[data-testid="stSidebar"] {{ min-width: 260px; }}
@media (max-width: 760px) {{
  .block-container {{
    padding-left: 0.8rem !important;
    padding-right: 0.8rem !important;
    padding-top: 1rem !important;
  }}
  [data-testid="stHorizontalBlock"] {{
    flex-wrap: wrap !important;
    gap: 0.65rem !important;
  }}
  [data-testid="column"] {{
    min-width: min(100%, 280px) !important;
    flex: 1 1 100% !important;
  }}
  [data-testid="stSidebar"] {{ min-width: 0 !important; }}
  h1 {{ font-size: 1.65rem !important; }}
  h2 {{ font-size: 1.3rem !important; }}
  [data-testid="stPlotlyChart"] {{ overflow-x: auto; }}
}}
@media (min-width: 761px) and (max-width: 1100px) {{
  .block-container {{ padding-left: 1.2rem; padding-right: 1.2rem; }}
}}
</style>
""", unsafe_allow_html=True)

def chart_layout(fig, height=380):
    fig.update_layout(
        template="plotly_white" if theme == "Light" else "plotly_dark",
        paper_bgcolor=P["plot"], plot_bgcolor=P["plot"], font=dict(color=P["text"]),
        height=height, margin=dict(l=18,r=18,t=45,b=18),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    fig.update_xaxes(gridcolor=P["grid"], zerolinecolor=P["grid"])
    fig.update_yaxes(gridcolor=P["grid"], zerolinecolor=P["grid"])
    return fig

@st.cache_data(show_spinner=False)
def default_data():
    path = os.path.join(os.path.dirname(__file__), "data",
                        "PSX_Banking_Sector_10_Banks_OHLCV_2025-10_to_2026-10.csv")
    return load_default_data(path)

@st.cache_data(show_spinner=False)
def make_features(data):
    return build_features(data, horizon=21)

def money(v):
    return f"PKR {v:,.0f}"

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📈 Banking Risk Intelligence")
    st.caption("Banking Sector · GCN · Monte Carlo")
    st.selectbox("Display mode", ["Light", "Dark"],
                 index=0 if theme == "Light" else 1, key="app_theme")
    st.divider()
    page = st.radio("Navigation", [
        "Overview", "Data & Stock Analysis", "Sector Risk", "GNN Forecast",
        "Monte Carlo Simulation", "Methodology & Downloads"
    ])
    st.divider()
    st.caption("Data source: user-provided PSX historical CSV files")
    st.caption("Forecast horizon: 21 trading sessions")

# If theme changed, rerun so all chart and CSS colors update together.
if st.session_state.app_theme != theme:
    st.rerun()

# ---------- Data source ----------
st.title("Banking Risk Intelligence System")
st.caption("An Intelligent PSX Banking Sector Risk Forecasting Platform Using Graph Neural Networks, Stochastic Modeling, and Monte Carlo Simulation")

with st.sidebar:
    st.subheader("Data input")
    upload_mode = st.radio("Choose dataset", ["Bundled 10-bank dataset", "Upload CSV file(s)"], index=0)
    uploaded = st.file_uploader("Upload combined CSV or individual bank CSVs",
                                type=["csv"], accept_multiple_files=True,
                                disabled=(upload_mode == "Bundled 10-bank dataset"),
                                help="Required fields: Date, Symbol, Open, High, Low, Close_Adjusted, Volume.")
try:
    if upload_mode == "Upload CSV file(s)" and uploaded:
        raw = load_uploaded_files(uploaded)
        st.sidebar.success(f"Loaded {raw['Symbol'].nunique()} companies from uploaded CSVs.")
    else:
        raw = default_data()
except Exception as exc:
    st.error(f"Could not load the selected data: {exc}")
    st.stop()

validation = validate_dataset(raw)
if validation["companies"] > 10:
    st.warning("The instructor's limit is 10 companies per sector. Please upload no more than 10.")
    st.stop()
if validation["companies"] < 2:
    st.warning("At least two companies are needed to build a meaningful inter-company graph.")

all_features, labelled = make_features(raw)
symbols = sorted(raw["Symbol"].unique().tolist())
returns_wide = raw.pivot(index="Date", columns="Symbol", values="Close_Adjusted").sort_index().pct_change()
returns_wide = returns_wide.dropna(how="all").reindex(columns=symbols)
log_returns_wide = np.log(raw.pivot(index="Date", columns="Symbol", values="Close_Adjusted").sort_index()).diff()
log_returns_wide = log_returns_wide.dropna(how="all").reindex(columns=symbols)
latest_date = raw["Date"].max()

# ---------- Shared model run ----------
@st.cache_resource(show_spinner=False)
def cached_gcn(data_json: str):
    frame = pd.read_json(io.StringIO(data_json), orient="records")
    frame["Date"] = pd.to_datetime(frame["Date"])
    feat_all, lab = build_features(frame, horizon=21)
    return train_gcn(lab, feat_all)

if "gcn_result" not in st.session_state:
    st.session_state.gcn_result = None
if "gcn_error" not in st.session_state:
    st.session_state.gcn_error = None

def ensure_model():
    if st.session_state.gcn_result is None:
        with st.spinner("Training PyTorch GCN on the ten-bank graph. First run may take a little time..."):
            try:
                # Keep deterministic serialization for Streamlit resource cache.
                payload = raw.to_json(orient="records", date_format="iso")
                st.session_state.gcn_result = cached_gcn(payload)
                st.session_state.gcn_error = None
            except Exception as exc:
                st.session_state.gcn_error = str(exc)
                raise
    return st.session_state.gcn_result

# ---------- Pages ----------
if page == "Overview":
    st.markdown("### Market and dataset overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Banking companies", f"{validation['companies']}")
    c2.metric("Daily observations", f"{validation['rows']:,}")
    c3.metric("First date", validation["start"].strftime("%d %b %Y"))
    c4.metric("Latest date", validation["end"].strftime("%d %b %Y"))
    st.info("This application uses historical PSX data supplied with the project. Forecasts are model estimates, not guaranteed outcomes or investment recommendations.")
    close_pivot = raw.pivot(index="Date", columns="Symbol", values="Close_Adjusted").sort_index()
    left,right = st.columns([1.5,1])
    with left:
        fig = go.Figure()
        for sym in symbols:
            series = close_pivot[sym]
            normalized = series / series.dropna().iloc[0] * 100
            fig.add_trace(go.Scatter(x=normalized.index, y=normalized, name=sym, mode="lines"))
        fig.update_layout(title="Bank price performance (first available close = 100)",
                          xaxis_title="Date", yaxis_title="Normalized price")
        st.plotly_chart(chart_layout(fig), use_container_width=True)
    with right:
        latest_prices = raw.sort_values("Date").groupby("Symbol").tail(1)[["Symbol","Close_Adjusted","Volume"]]
        latest_prices = latest_prices.sort_values("Symbol")
        st.markdown("#### Latest available observations")
        st.dataframe(latest_prices.rename(columns={"Close_Adjusted":"Adjusted close"}).round(2),
                     use_container_width=True, hide_index=True)
    st.markdown("#### Dataset validation")
    v1,v2,v3 = st.columns(3)
    v1.metric("Missing values", validation["missing"])
    v2.metric("Duplicate bank-date rows", validation["duplicates"])
    v3.metric("Observations per bank", f"{validation['min_observations']}–{validation['max_observations']}")
    st.caption("The bundled one-year sample contains 271 daily observations per bank. If you upload different files, the dates and counts update automatically.")

elif page == "Data & Stock Analysis":
    st.markdown("### Explore individual banking stocks")
    selected = st.selectbox("Select bank", symbols)
    bank = raw[raw["Symbol"] == selected].sort_values("Date")
    a,b,c = st.columns(3)
    last = bank.iloc[-1]
    a.metric("Latest adjusted close", f"PKR {last['Close_Adjusted']:,.2f}")
    b.metric("Latest volume", f"{last['Volume']:,.0f}")
    b2 = bank["Close_Adjusted"].pct_change().std() * np.sqrt(252) * 100
    c.metric("Annualized historical volatility", f"{b2:.2f}%")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bank["Date"], y=bank["Close_Adjusted"], name="Adjusted close", fill="tozeroy"))
    fig.update_layout(title=f"{selected} adjusted closing-price history", xaxis_title="Date", yaxis_title="PKR")
    st.plotly_chart(chart_layout(fig), use_container_width=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=bank["Date"], y=bank["Volume"], name="Volume"))
    fig2.update_layout(title=f"{selected} daily trading volume", xaxis_title="Date", yaxis_title="Shares / reported volume")
    st.plotly_chart(chart_layout(fig2), use_container_width=True)
    st.markdown("#### OHLCV records")
    st.dataframe(bank, use_container_width=True, hide_index=True,
                 theme="dark" if theme == "Dark" else "light")
    st.download_button("Download selected bank CSV", bank.to_csv(index=False).encode("utf-8"),
                       file_name=f"{selected}_PSX_OHLCV.csv", mime="text/csv")

elif page == "Sector Risk":
    st.markdown("### Cross-bank risk and relationships")
    risk = all_features.dropna(subset=["Volatility_21D"]).groupby("Symbol").tail(1)
    risk = risk[["Symbol","Volatility_21D","Volatility_5D"]].sort_values("Volatility_21D", ascending=False)
    fig = px.bar(risk, x="Symbol", y="Volatility_21D", color="Volatility_21D",
                 title="Latest 21-session annualized historical volatility by bank",
                 labels={"Volatility_21D":"Annualized volatility","Symbol":"Bank"})
    st.plotly_chart(chart_layout(fig), use_container_width=True)
    corr = log_returns_wide.corr().fillna(0)
    heat = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                                     zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                                     text=np.round(corr.values,2), texttemplate="%{text}"))
    heat.update_layout(title="Daily log-return correlation matrix", height=560)
    st.plotly_chart(chart_layout(heat, 560), use_container_width=True)
    st.dataframe(risk.rename(columns={"Volatility_21D":"21D annualized volatility",
                                      "Volatility_5D":"5D annualized volatility"}).round(4),
                 use_container_width=True, hide_index=True)

elif page == "GNN Forecast":
    st.markdown("### PyTorch Graph Convolutional Network (GCN)")
    st.write("Each bank is a node. Correlation-based relationships form graph edges. The GCN combines each bank's own features with information from connected banks to estimate next-21-session annualized volatility.")
    with st.expander("What goes into the GCN?"):
        st.markdown("""
        - **Nodes:** the selected PSX banking companies.
        - **Edges:** absolute correlations between daily log returns, estimated using training data for the backtest.
        - **Node features:** daily log return, 5-session annualized volatility, 21-session annualized volatility and log-volume change.
        - **Target:** realized annualized volatility over the next 21 trading-session returns.
        - **Architecture:** two graph-convolution layers with ReLU and dropout, implemented in PyTorch.
        - **Validation:** chronological test period with a 21-observation purge around split boundaries to reduce forward-target overlap.
        """)
    if st.button("Train / run GCN and generate forecast", type="primary", use_container_width=True):
        st.session_state.gcn_result = None
        st.session_state.gcn_error = None
    try:
        result = ensure_model()
        forecast = forecast_latest(result, all_features)
        m = result["metrics"]
        a,b,c,d = st.columns(4)
        a.metric("Test MAE", f"{m['MAE']:.4f}")
        b.metric("Test RMSE", f"{m['RMSE']:.4f}")
        c.metric("Baseline MAE", f"{m['Baseline_MAE']:.4f}")
        d.metric("Best validation epoch", f"{m['Best_Epoch']}")
        st.caption("MAE and RMSE are in annualized volatility units (decimal scale). Compare GCN errors with the historical-volatility baseline; lower is better.")
        fig = px.bar(forecast.sort_values("Forecast_Annualized_Volatility", ascending=False),
                     x="Symbol", y="Forecast_Annualized_Volatility", color="Forecast_Annualized_Volatility",
                     title="GCN forecast: next 21 trading sessions",
                     labels={"Forecast_Annualized_Volatility":"Annualized volatility"})
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        shown = forecast.copy()
        shown["Forecast_Annualized_Volatility_%"] = shown["Forecast_Annualized_Volatility"] * 100
        shown["Latest_Historical_Volatility_21D_%"] = shown["Latest_Historical_Volatility_21D"] * 100
        st.dataframe(shown[["Symbol","Forecast_Annualized_Volatility_%","Latest_Historical_Volatility_21D_%","Forecast_As_Of"]].round(2),
                     use_container_width=True, hide_index=True)
        st.download_button("Download GCN volatility forecasts", forecast.to_csv(index=False).encode("utf-8"),
                           file_name="PSX_GCN_21D_Volatility_Forecasts.csv", mime="text/csv")
        with st.expander("Backtest: actual vs GCN vs historical baseline"):
            ev = result["evaluation"].reset_index(drop=True).reset_index(names="Test sample")
            ev_long = ev.melt(id_vars="Test sample", var_name="Model", value_name="Annualized volatility")
            fig2 = px.line(ev_long, x="Test sample", y="Annualized volatility", color="Model",
                           title="Out-of-sample volatility comparison")
            st.plotly_chart(chart_layout(fig2), use_container_width=True)
        st.caption(f"Training graph: {len(result['symbols'])} nodes. Train samples: {m['Train_Samples']}; test samples: {m['Test_Samples']}.")
    except Exception as exc:
        st.error(f"GCN could not run: {exc}")
        st.info("Check that every bank has enough consecutive daily observations and valid OHLCV columns.")

elif page == "Monte Carlo Simulation":
    st.markdown("### Monte Carlo banking portfolio risk")
    st.write("This simulation uses GCN volatility forecasts and historical return correlations to generate correlated 21-session portfolio scenarios.")
    try:
        result = ensure_model()
        forecast = forecast_latest(result, all_features)
        with st.form("simulation_form"):
            value = st.number_input("Portfolio value (PKR)", min_value=1000.0, value=1_000_000.0, step=50_000.0)
            confidence = st.select_slider("VaR confidence level", options=[0.90,0.95,0.975,0.99], value=0.95)
            sims = st.select_slider("Number of simulations", options=[5000,10000,20000,30000], value=20000)
            st.markdown("#### Portfolio weights (%)")
            default_weights = {s: 100/len(symbols) for s in symbols}
            cols = st.columns(2)
            weights = {}
            for i,sym in enumerate(symbols):
                with cols[i % 2]:
                    weights[sym] = st.number_input(sym, min_value=0.0, max_value=100.0,
                                                   value=float(default_weights[sym]), step=1.0, key=f"weight_{sym}")
            run = st.form_submit_button("Run Monte Carlo simulation", type="primary", use_container_width=True)
        if run:
            if sum(weights.values()) <= 0:
                st.error("Set at least one positive portfolio weight.")
            else:
                # Historical correlations are calculated from the latest available one-year return panel.
                corr_returns = log_returns_wide.dropna(how="all")
                summary, cumulative, simulations_df = run_monte_carlo(
                    corr_returns, forecast, weights, value, 21, sims, confidence
                )
                x1,x2,x3,x4 = st.columns(4)
                x1.metric(f"{confidence:.0%} VaR", money(summary["VaR"]))
                x2.metric(f"{confidence:.0%} CVaR", money(summary["CVaR"]))
                x3.metric("Probability of loss", f"{summary['Probability_of_Loss']:.1%}")
                x4.metric("Median 21D return", f"{summary['Median_Return']:.2%}")
                fig = px.histogram(x=cumulative*100, nbins=65, title="Simulated 21-session portfolio returns",
                                   labels={"x":"21-session portfolio return (%)","y":"Scenario count"})
                fig.add_vline(x=-summary["VaR"]/value*100, line_dash="dash",
                              annotation_text=f"VaR loss threshold: {-summary['VaR']/value:.2%}")
                st.plotly_chart(chart_layout(fig), use_container_width=True)
                summary_df = pd.DataFrame([summary])
                st.dataframe(summary_df, use_container_width=True, hide_index=True,
                                 theme="dark" if theme == "Dark" else "light")
                st.download_button("Download Monte Carlo scenario results",
                                   simulations_df.to_csv(index=False).encode("utf-8"),
                                   file_name="PSX_Monte_Carlo_Scenarios.csv", mime="text/csv")
                st.download_button("Download risk summary",
                                   summary_df.to_csv(index=False).encode("utf-8"),
                                   file_name="PSX_Portfolio_Risk_Summary.csv", mime="text/csv")
    except Exception as exc:
        st.error(f"Simulation could not run: {exc}")

elif page == "Methodology & Downloads":
    st.markdown("### Project methodology")
    st.markdown("""
    **Research objective:** Estimate next-month volatility for PSX banking stocks using a graph neural network, then assess a banking portfolio's downside risk through Monte Carlo simulation.

    **Data:** Daily OHLCV observations for up to ten companies from one sector. The bundled sample contains ABL, AKBL, BAFL, BAHL, BOP, HBL, MCB, MEBL, NBP and UBL from 1 October 2025 to 30 October 2026.

    **Important data treatment:** The source's closing-price field is named `Close_Adjusted`. It is preserved as such. Returns and volatility are calculated from this adjusted-close series. Open, High and Low are retained as source fields; range-based indicators are not calculated because their adjustment basis may differ.

    **GNN:** Banks are nodes; correlation-weighted relationships are edges. A two-layer PyTorch GCN learns a mapping from node features and graph structure to forward realized volatility.

    **Risk simulation:** Correlated multivariate daily returns are simulated for 21 sessions using GCN volatility forecasts and the historical correlation matrix. VaR is the selected quantile of simulated losses; CVaR is the average loss beyond that VaR threshold.
    """)
    st.markdown("### Current dataset")
    st.dataframe(raw.head(20), use_container_width=True, hide_index=True,
                 theme="dark" if theme == "Dark" else "light")
    st.download_button("Download combined OHLCV dataset", raw.to_csv(index=False).encode("utf-8"),
                       file_name="PSX_10_Bank_OHLCV.csv", mime="text/csv")
    st.download_button("Download data validation summary",
                       pd.DataFrame([validation]).drop(columns=["symbols"]).to_csv(index=False).encode("utf-8"),
                       file_name="PSX_Data_Validation.csv", mime="text/csv")
    st.markdown("### Limitations")
    st.caption("This is an academic risk-analysis prototype. It uses a limited historical sample, a simplified correlation graph and a zero-drift Monte Carlo assumption. Forecasts are uncertain and should not be treated as investment advice.")
