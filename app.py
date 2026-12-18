import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.tsa.arima.model import ARIMA

# ── Konfigurasi ─────────────────────────────────────────────────────────────
XLSX_NAME = "data_saham_TLKM.xlsx"
FILES = {
    "hist": "tlkm_historical.csv",
    "roll": "tlkm_rolling_eval.csv",
    "fc": "tlkm_forecast_10d.csv",
}
REQ = {
    "hist": {"Date", "Close", "Return", "Split"},
    "roll": {"Date", "Actual_Return", "Pred_Return", "Actual_Vol_Proxy", "Pred_Sigma"},
    "fc": {"Horizon", "Forecast_Return", "Forecast_Sigma"},
}
# Palet "Senja": ungu, mint, rose, amber
NAVY, BLUE, TEAL, CORAL, AMBER, SLATE = "#2E1065", "#7C3AED", "#0D9488", "#F43F5E", "#F59E0B", "#7C6F9B"
FONT = "DM Sans"

# ── Hasil model final (dari Output R: Revisi-ArchGarch_TLKM.docx) ───────────
OMEGA, ALPHA, BETA, NU = 0.000003, 0.037616, 0.954539, 5.232153
PERSIST = ALPHA + BETA  # 0.992155

PARAMS = [  # (nama, estimasi, p-value Optimal Parameters)
    ("mu", -0.000068, 0.849844),
    ("ma1", -0.076766, 0.007379),
    ("ma2", -0.076738, 0.007670),
    ("ma3", 0.038975, 0.160625),
    ("ma4", -0.032318, 0.245237),
    ("ma5", -0.047960, 0.093801),
    ("omega", 0.000003, 0.578726),
    ("alpha1", 0.037616, 0.044403),
    ("beta1", 0.954539, 0.000000),
    ("shape (ν)", 5.232153, 0.000002),
]

INFO = [
    ("LogLikelihood", 3098.243, 3),
    ("AIC (per obs.)", -5.3246, 4),
    ("BIC (per obs.)", -5.2810, 4),
    ("Shibata", -5.3247, 4),
    ("Hannan-Quinn", -5.3081, 4),
]

DIAG = [
    ("Ljung-Box residual (z)", "X² = 6,6743", "df 5", 0.2460),
    ("Ljung-Box kuadrat residual (z²)", "X² = 10,230", "df 10", 0.4205),
    ("ARCH-LM (z)", "χ² = 12,645", "df 10", 0.2442),
]

# 7. Pemilihan orde GARCH (mean_order = c(0,5) / MA(5), sGARCH Student-t)
GARCH_ORDER_COMP = [
    ("sGARCH(1,0)", -5.299653, -5.260424, -5.299772, -5.284851, False),
    ("sGARCH(1,1)", -5.324557, -5.280970, -5.324704, -5.308111, True),
    ("sGARCH(1,2)", -5.323761, -5.275815, -5.323939, -5.305670, False),
    ("sGARCH(2,2)", -5.322037, -5.269732, -5.322248, -5.302301, False),
]

# Tahap 4: Perbandingan 10 kandidat ARMA awal (AIC total dari arima(..., method="ML"))
ARMA_INIT = [
    ("MRt1 · ARMA(1,0,6)", -6050.010, False),
    ("MRt2 · ARMA(0,0,2)", -6046.542, False),
    ("MRt3 · ARMA(1,0,2)", -6046.620, False),
    ("MRt4 · ARMA(2,0,2)", -6044.903, False),
    ("MRt5 · ARMA(1,0,3)", -6044.743, False),
    ("MRt6 · MA(5) / ARIMA(0,0,5)", -6053.498, True),
    ("MRt7 · ARMA(1,0,5)", -6052.070, False),
    ("MRt8 · ARMA(2,0,5)", -6049.823, False),
    ("MRt9 · ARMA(3,0,5)", -6048.523, False),
    ("MRt10 · MA(6) / ARIMA(0,0,6)", -6052.012, False),
]

RET = dict(rmse=0.03012965, mae=0.02063071, rmse_b=0.03045045)
VOL = dict(rmse=0.002836785, mae=0.00104081, rmse_b=0.002894227)

# Proyeksi 10 hari dari output ramalTLKM (MA(5)-sGARCH(1,1) data penuh)
FORECAST_R = pd.DataFrame({
    "Horizon": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Forecast_Return": [
        0.0015880, -0.0024970, 0.00004781, -0.0001717, -0.0007577,
        -0.0002050, -0.0002050, -0.0002050, -0.0002050, -0.0002050,
    ],
    "Forecast_Sigma": [
        0.02239, 0.02237, 0.02234, 0.02231, 0.02229,
        0.02226, 0.02224, 0.02222, 0.02220, 0.02218,
    ],
})

st.set_page_config(
    page_title="Analisis & Proyeksi Volatilitas Saham PT Telkom Indonesia Tbk | MA(5)–sGARCH(1,1)",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Util ────────────────────────────────────────────────────────────────────
def H(s):
    return " ".join(l.strip() for l in s.splitlines())


def f(x, d=4):
    return f"{x:,.{d}f}".translate(str.maketrans(",.", ".,"))


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "ns"


def bar(parts):
    return (
        '<div class="bar">'
        + "".join(f'<i style="width:{p:.2f}%;background:{c}"></i>' for p, c in parts)
        + "</div>"
    )


def kpi(lbl, val, sub, note="", accent=""):
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    return (
        f'<div class="panel kpi {accent}">'
        f'<div class="kpi-top"><div class="lbl">{lbl}</div><div class="val">{val}</div></div>'
        f'<div class="kpi-foot"><div class="sub">{sub}</div>{note_html}</div></div>'
    )


def trow(title, detail, verdict, kind):
    return (
        f'<div class="trow">'
        f'<div class="trow-head"><span class="tt">{title}</span>'
        f'<span class="badge b-{kind}">{verdict}</span></div>'
        f'<div class="td mono">{detail}</div></div>'
    )


def style(fig, h=480):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=h,
        margin=dict(l=16, r=16, t=42, b=20),
        hovermode="x unified",
        separators=",.",
        font=dict(family=FONT, color=NAVY),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=NAVY)),
        hoverlabel=dict(font_family="JetBrains Mono", bgcolor=NAVY, font_color="#FAF5FF"),
    )
    fig.update_xaxes(gridcolor="#F0E8FC", zeroline=False, tickfont=dict(color="#4C3B7A"))
    fig.update_yaxes(gridcolor="#F0E8FC", zeroline=False, tickfont=dict(color="#4C3B7A"))
    return fig


@st.cache_data
def get_ma5_residuals(train_returns):
    """Fit MA(5) / ARIMA(0,0,5) pada data latih untuk memperoleh residualnya."""
    r = pd.Series(np.asarray(train_returns, dtype=float)).dropna()
    model = ARIMA(r, order=(0, 0, 5), trend="c")
    res = model.fit()
    return np.asarray(res.resid, dtype=float)


def make_qq_fig(residuals):
    """Q-Q plot residual MA(5) terhadap distribusi Normal (full width & rapi)."""
    r = np.asarray(residuals, dtype=float)
    r = r[~np.isnan(r)]
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    x_line = np.array([osm.min(), osm.max()])
    y_line = slope * x_line + intercept

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=osm,
        y=osr,
        mode="markers",
        name="Kuantil sampel (Residual MA(5))",
        marker=dict(color=BLUE, size=5, opacity=0.78),
        hovertemplate="Teoretis: %{x:.3f}<br>Residual: %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        name="Garis Normal",
        line=dict(color=CORAL, width=2.2, dash="dash"),
        hoverinfo="skip",
    ))
    fig.update_xaxes(title_text="Kuantil teoretis (Normal)", range=[osm.min() - 0.15, osm.max() + 0.15])
    fig.update_yaxes(title_text="Kuantil sampel (Residual MA(5))")
    fig = style(fig, 380)
    fig.update_layout(
        hovermode="closest",
        margin=dict(l=48, r=24, t=40, b=44),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=NAVY)),
    )
    return fig


# ── CSS (Tema "Senja": bentuk organik, gradien, ungu–pink–mint) ─────────────
st.markdown(H("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@500;700&display=swap');
:root{
  --ink:#2E1065; --mut:#6B5B95; --line:#EADFFB;
  --violet:#7C3AED; --pink:#EC4899; --mint:#14B8A6; --sun:#F59E0B; --sky:#38BDF8;
  --card:#FFFFFF;
}
.stApp{
  background:linear-gradient(160deg,#F5F3FF 0%,#FAF5FF 50%,#FDF2F8 100%) !important;
  color:var(--ink)!important; font-family:'DM Sans',sans-serif;
}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stToolbarActions"]{display:none!important}
header[data-testid="stHeader"]{background:transparent!important}
.block-container{padding-top:1.6rem;max-width:1380px}

/* Sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#EDE9FE 0%,#FCE7F3 100%)!important;border-right:none;border-radius:0 32px 32px 0}
[data-testid="stSidebar"] *{color:var(--ink)!important}
[data-testid="stSidebar"] .stCaption,[data-testid="stSidebar"] small{color:var(--mut)!important}

h1,h2,h3,h4{font-family:'Bricolage Grotesque',sans-serif!important;letter-spacing:-.015em;color:var(--ink)!important}
.mono{font-family:'JetBrains Mono',monospace;font-variant-numeric:tabular-nums}

/* Hero: banner gradien dengan blob */
.hero{
  position:relative; overflow:hidden; padding:30px 36px 22px; margin-bottom:1.3rem;
  background:linear-gradient(120deg,#5B21B6 0%,#7C3AED 55%,#C026D3 100%);
  border-radius:44px 44px 44px 10px;
  box-shadow:0 22px 40px -20px rgba(124,58,237,.55);
}
.hero::before,.hero::after{content:"";position:absolute;border-radius:50%;pointer-events:none}
.hero::before{width:260px;height:260px;right:-60px;top:-90px;background:rgba(255,255,255,.14)}
.hero::after{width:170px;height:170px;right:150px;bottom:-95px;background:rgba(255,255,255,.10)}
.hero h1{font-size:2.15rem;font-weight:800;margin:0;line-height:1.2;color:#fff!important;position:relative;max-width:30ch}
.hero p{color:#F5EBFF;max-width:70ch;margin:.55rem 0 1rem;line-height:1.55;font-size:.95rem;position:relative}
.meta{display:flex;flex-wrap:wrap;gap:8px;position:relative}
.meta span{font-size:.76rem;font-weight:500;color:#fff;padding:4px 14px;border-radius:999px;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.3)}

/* Panel: sudut asimetris, bayangan berwarna */
.panel{
  background:var(--card); border-radius:30px 30px 30px 8px; padding:20px 22px;
  box-shadow:0 14px 34px -18px rgba(124,58,237,.35); box-sizing:border-box;
  height:100%; overflow-x:auto; position:relative;
}
.panel h4{margin:0 0 .55rem;font-size:1.05rem}

/* KPI: kartu gradien, tiap kartu punya sudut tajam berbeda */
.kpi{display:flex;flex-direction:column;justify-content:space-between;height:184px;min-height:184px;max-height:184px;padding:18px 22px;overflow:hidden;color:#fff;border:none}
.kpi::after{content:"";position:absolute;width:130px;height:130px;border-radius:50%;right:-38px;top:-42px;background:rgba(255,255,255,.16)}
.kpi::before{content:"";position:absolute;width:70px;height:70px;border-radius:50%;right:46px;bottom:-30px;background:rgba(255,255,255,.10)}
.kpi.blue {background:linear-gradient(135deg,#6D28D9,#8B5CF6);border-radius:38px 38px 38px 8px}
.kpi.teal {background:linear-gradient(135deg,#0F766E,#0D9488);border-radius:8px 38px 38px 38px}
.kpi.amber{background:linear-gradient(135deg,#1D4ED8,#3B82F6);border-radius:38px 8px 38px 38px}
.kpi.coral{background:linear-gradient(135deg,#A21CAF,#D946EF);border-radius:38px 38px 8px 38px}
.kpi .lbl{color:rgba(255,255,255,.85);font-size:.82rem;font-weight:700;margin-bottom:8px;position:relative}
.kpi .val{font-family:'JetBrains Mono',monospace;font-size:1.4rem;font-weight:700;color:#fff;white-space:nowrap;line-height:1.25;margin-bottom:8px;position:relative}
.kpi .sub{color:#fff;font-size:.78rem;line-height:1.4;position:relative}
.kpi-note{color:rgba(255,255,255,.82);font-size:.73rem;margin-top:3px;line-height:1.35;position:relative}

/* Badge */
.badge{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.71rem;font-weight:700;white-space:nowrap}
.b-gold{color:#92400E;background:#FEF3C7}
.b-teal{color:#0F766E;background:#CCFBF1}
.b-coral{color:#9F1239;background:#FFE4E6}
.b-blue{color:#5B21B6;background:#EDE9FE}
.b-mut{color:#6B5B95;background:#F3EEFB}

/* Bar */
.bar{height:9px;border-radius:999px;background:#F3EEFB;overflow:hidden;display:flex;margin:4px 0}
.bar i{display:block;height:100%;border-radius:999px}

/* Temuan */
.trow{display:flex;flex-direction:column;gap:3px;padding:9px 0;border-bottom:2px dotted var(--line)}
.trow:last-child{border-bottom:none}
.trow-head{display:flex;justify-content:space-between;align-items:center;gap:8px;width:100%}
.tt{font-weight:700;font-size:.87rem}
.td{color:var(--mut);font-size:.77rem;line-height:1.4}

/* Statistik: 4 kotak pastel dengan bentuk berbeda */
.stat-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin:12px 0 8px}
.stat-box{border-radius:22px 22px 22px 6px;padding:10px 14px}
.stat-box:nth-child(1){background:#EDE9FE;border-radius:22px 22px 6px 22px}
.stat-box:nth-child(2){background:#CCFBF1;border-radius:22px 22px 22px 6px}
.stat-box:nth-child(3){background:#FEF3C7;border-radius:6px 22px 22px 22px}
.stat-box:nth-child(4){background:#FFE4E6;border-radius:22px 6px 22px 22px}
.stat-box .sl{font-size:.71rem;color:var(--mut);font-weight:700}
.stat-box .sv{font-family:'JetBrains Mono',monospace;font-size:.95rem;font-weight:700;margin-top:1px}

.note{color:#4C3B7A;font-size:.86rem;line-height:1.55;margin-bottom:8px}

/* Tabel */
.tbl{width:100%;border-collapse:separate;border-spacing:0}
.tbl th{text-align:left;color:var(--mut);font-weight:700;font-size:.77rem;padding:9px 8px;background:#F5F0FF}
.tbl th:first-child{border-radius:14px 0 0 14px}
.tbl th:last-child{border-radius:0 14px 14px 0}
.tbl td{padding:9px 8px;border-bottom:2px dotted var(--line);font-size:.86rem}
.tbl tr.best td{background:linear-gradient(90deg,#EDE9FE,#FCE7F3)}
.tbl tr.best td:first-child{border-radius:14px 0 0 14px}
.tbl tr.best td:last-child{border-radius:0 14px 14px 0}

/* Tab berbentuk pil */
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:none;padding:6px;background:rgba(255,255,255,.7);border-radius:999px;width:fit-content}
.stTabs [data-baseweb="tab-border"],.stTabs [data-baseweb="tab-highlight"]{display:none!important}
.stTabs [data-baseweb="tab"]{border-radius:999px;padding:6px 18px;background:transparent}
.stTabs [data-baseweb="tab"] p{font-family:'Bricolage Grotesque',sans-serif;color:var(--mut)!important;font-weight:700}
.stTabs [aria-selected="true"]{background:linear-gradient(120deg,#7C3AED,#EC4899)!important}
.stTabs [aria-selected="true"] p{color:#fff!important}

/* Grafik Plotly dibungkus kartu organik */
[data-testid="stPlotlyChart"]{background:#fff;border-radius:34px 34px 34px 8px;padding:12px 10px 4px;box-shadow:0 14px 34px -18px rgba(124,58,237,.35)}
[data-testid="stAlert"] p{color:var(--ink)!important}
[data-testid="stExpander"]{border:none!important;background:#fff;border-radius:24px 24px 24px 8px;box-shadow:0 14px 34px -18px rgba(124,58,237,.3)}
</style>
"""), unsafe_allow_html=True)


# ── Data ────────────────────────────────────────────────────────────────────
def from_xlsx(raw):
    d = pd.read_excel(raw, sheet_name=0)
    cols = {str(c).strip().lower(): c for c in d.columns}
    date = next((cols[k] for k in ("date", "tanggal", "datetime", "index", "price", "unnamed: 0") if k in cols), None)
    close = next((c for k, c in cols.items() if k == "close" or k.endswith(".close")), None)
    if date is None or close is None:
        raise ValueError(f"Kolom Date/Close tidak ada. Kolom di file: {list(d.columns)}")
    d = pd.DataFrame({
        "Date": pd.to_datetime(d[date], errors="coerce"),
        "Close": pd.to_numeric(d[close], errors="coerce"),
    }).dropna()
    d["Date"] = d["Date"].dt.normalize()
    d = d.sort_values("Date").reset_index(drop=True)
    # Simple return: diff(Close) / head(Close, -1)
    d["Return"] = d["Close"].pct_change()
    d = d.dropna(subset=["Return"]).reset_index(drop=True)
    d["Split"] = np.where(d.index < int(len(d) * 0.8), "Train", "Test")
    return d


@st.cache_data
def fallback_roll(hist_df):
    """Simulasi rolling σ hanya jika tlkm_rolling_eval.csv tidak ada."""
    test = hist_df[hist_df.Split == "Test"].copy().reset_index(drop=True)
    r = hist_df["Return"].values
    n = len(r)
    h = np.empty(n)
    h[0] = OMEGA / (1 - PERSIST)
    for i in range(1, n):
        h[i] = OMEGA + ALPHA * r[i - 1] ** 2 + BETA * h[i - 1]
    nt = int(n * 0.8)
    return pd.DataFrame({
        "Date": test["Date"],
        "Actual_Return": test["Return"],
        "Pred_Return": -0.000068,
        "Actual_Vol_Proxy": np.abs(test["Return"]),
        "Pred_Sigma": np.sqrt(h[nt:]),
    })


@st.cache_data
def load_local_data():
    here = Path(__file__).parent
    folders = [here, here / "data"]
    out, src = {}, {}

    hist_df = None
    for fld in folders:
        p_csv, p_xlsx = fld / FILES["hist"], fld / XLSX_NAME
        if p_csv.exists():
            d = pd.read_csv(p_csv)
            if REQ["hist"] <= set(d.columns):
                hist_df, src["hist"] = d, "CSV GitHub"
                break
        if p_xlsx.exists():
            hist_df, src["hist"] = from_xlsx(io.BytesIO(p_xlsx.read_bytes())), "XLSX GitHub"
            break

    if hist_df is None:
        st.error("File `data_saham_TLKM.xlsx` atau `tlkm_historical.csv` tidak ditemukan di repository GitHub.")
        st.stop()
    hist_df["Date"] = pd.to_datetime(hist_df["Date"])
    out["hist"] = hist_df

    roll_df = None
    for fld in folders:
        p = fld / FILES["roll"]
        if p.exists():
            d = pd.read_csv(p)
            if REQ["roll"] <= set(d.columns):
                roll_df, src["roll"] = d, "CSV GitHub"
                break
    if roll_df is None:
        roll_df, src["roll"] = fallback_roll(hist_df), "GARCH(1,1) rekursif"
    roll_df["Date"] = pd.to_datetime(roll_df["Date"])
    out["roll"] = roll_df

    fc_df = None
    for fld in folders:
        p = fld / FILES["fc"]
        if p.exists():
            d = pd.read_csv(p)
            if REQ["fc"] <= set(d.columns):
                fc_df, src["fc"] = d, "CSV GitHub"
                break
    if fc_df is None:
        fc_df, src["fc"] = FORECAST_R.copy(), "Output R"
    fc_df["Horizon"] = fc_df["Horizon"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    out["fc"] = fc_df.sort_values("Horizon").reset_index(drop=True)

    return out, src


data, src = load_local_data()
hist, roll, fc = data["hist"], data["roll"], data["fc"]
s1, s10 = fc.Forecast_Sigma.iloc[0], fc.Forecast_Sigma.iloc[-1]
half_life = np.log(0.5) / np.log(PERSIST)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Volatilitas Saham Telkom Indonesia")
    st.caption("Model final: MA(5)–sGARCH(1,1) · Student-t")
    st.caption(
        " · ".join(f"{n}: {src[k]}" for k, n in (("hist", "Historis"), ("roll", "Evaluasi"), ("fc", "Proyeksi")))
    )
    st.divider()
    opt = st.radio("Rentang data", ["Semua", "Train 80%", "Test 20%"])

# ── Hero + KPI ──────────────────────────────────────────────────────────────
st.markdown(H("""
<div class="hero"><h1>Analisis & Proyeksi Volatilitas Saham PT Telkom Indonesia Tbk</h1>
<p>Pemodelan return dan risiko harian PT Telkom Indonesia (Persero) Tbk menggunakan metode MA(5)–sGARCH(1,1) berdistribusi Student-t:
dari identifikasi volatility clustering, pemilihan orde GARCH, hingga proyeksi 10 hari bursa ke depan.</p>
<div class="meta"><span>PT Telkom Indonesia (Persero) Tbk (TLKM.JK)</span><span>Yahoo Finance</span>
<span>1.451 observasi return</span><span>Latih 1.160 (80%)</span><span>Uji 291 (20%)</span></div></div>
"""), unsafe_allow_html=True)

gain = (VOL["rmse_b"] - VOL["rmse"]) / VOL["rmse_b"]
c = st.columns(4)
c[0].markdown(H(kpi(
    "Persistensi Volatilitas",
    f(PERSIST, 4),
    f"α₁ ({f(ALPHA, 4)}) + β₁ ({f(BETA, 4)})",
    f"Half-life sekitar {half_life:.0f} hari bursa (tinggi)",
    "teal",
)), unsafe_allow_html=True)
c[1].markdown(H(kpi(
    "Model Terbaik",
    f"AIC {f(-5.3246, 4)}",
    "MA(5)–sGARCH(1,1) · Distribusi Student-t",
    f"Derajat bebas ν = {f(NU, 2)} (per obs. / rugarch)",
    "amber",
)), unsafe_allow_html=True)
c[2].markdown(H(kpi(
    "RMSE Volatilitas",
    f(VOL["rmse"], 6),
    f"Turun {gain:.2%}".replace(".", ",") + f" dari variansi konstan ({f(VOL['rmse_b'], 6)})",
    "Evaluasi 1-step rolling (291 data uji)",
    "blue",
)), unsafe_allow_html=True)
c[3].markdown(H(kpi(
    "Proyeksi Risiko Harian (T+1)",
    f"σ {f(s1, 5)}",
    f"Setara risiko ±{f(s1 * 100, 2)}% per hari",
    f"T+10: {f(s10, 5)} ({(s10 / s1 - 1):+.1%})".replace(".", ","),
    "coral",
)), unsafe_allow_html=True)
st.write("")

t1, t2, t3, t4 = st.tabs([
    "Dinamika pasar",
    "Evaluasi 1-step rolling",
    "Proyeksi 10 hari",
    "Lab parameter & diagnostik",
])

# ── Tab 1 ───────────────────────────────────────────────────────────────────
with t1:
    sd = hist.loc[hist.Split == "Train", "Return"].std()
    view = hist if opt == "Semua" else hist[hist.Split == opt.split()[0]]
    ext = view[view.Return.abs() > 3 * sd]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.14,
        subplot_titles=("Harga penutupan (Rp)", "Return harian"),
    )
    fig.add_trace(go.Scatter(x=view.Date, y=view.Close, name="Close", line=dict(color=BLUE, width=1.6), hovertemplate="%{y:,.0f}"), 1, 1)
    fig.add_trace(go.Scatter(x=view.Date, y=view.Return, name="Return", line=dict(color=TEAL, width=1.1), hovertemplate="%{y:.4f}"), 2, 1)
    fig.add_trace(go.Scatter(x=ext.Date, y=ext.Return, mode="markers", name="Guncangan ekstrem (|r| > 3σ)", marker=dict(color=CORAL, size=6), hovertemplate="%{y:.4f}"), 2, 1)
    test = view[view.Split == "Test"]
    if len(test):
        for rw in (1, 2):
            label = dict(annotation_text="Data uji", annotation_position="top left", annotation_font_color=AMBER) if rw == 1 else {}
            fig.add_vrect(x0=test.Date.min(), x1=test.Date.max(), fillcolor=AMBER, opacity=0.10, line_width=0, row=rw, col=1, **label)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    style(fig, 580).update_layout(
        margin=dict(l=16, r=16, t=78, b=24),
        legend=dict(orientation="h", y=1.13, yanchor="bottom", x=0, font=dict(color=NAVY)),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    st.write("")
    A, B = st.columns(2, gap="medium")

    A.markdown(H(f"""
    <div class="panel" style="height:445px">
      <h4>Temuan utama</h4>
      <p class="note">Return saham PT Telkom Indonesia Tbk bergerombol: periode tenang dan bergejolak datang berkelompok, dan {len(ext)} hari pada rentang
      ini melewati 3σ data latih (titik merah). Kurtosis tinggi (11,24) dan ekor tebal mendasari pemodelan GARCH berdistribusi Student-t.</p>
      <div class="stat-grid" style="margin-top:24px;gap:14px">
        <div class="stat-box" style="padding:16px 18px"><div class="sl">Mean</div><div class="sv">−0,000122</div></div>
        <div class="stat-box" style="padding:16px 18px"><div class="sl">SD</div><div class="sv">0,021027</div></div>
        <div class="stat-box" style="padding:16px 18px"><div class="sl">Skewness</div><div class="sv">0,108635</div></div>
        <div class="stat-box" style="padding:16px 18px"><div class="sl">Kurtosis</div><div class="sv">11,236131</div></div>
      </div>
    </div>"""), unsafe_allow_html=True)

    B.markdown(H(f"""
    <div class="panel" style="height:445px">
      <h4>Uji diagnostik &amp; pemilihan model mean</h4>
      {trow("Uji ADF harga (D.TLKM)", "Dickey-Fuller = −2,0665 · lag 11 · p = 0,5502", "Tidak stasioner", "coral")}
      {trow("Uji ADF return (train)", "Dickey-Fuller = −11,115 · lag 10 · p = 0,01", "Stasioner", "teal")}
      {trow("Shapiro-Wilk (residual MA(5))", "W = 0,97798 · p = 2,75e-12", "Tidak normal", "coral")}
      {trow("Ljung-Box (residual MA(5))", "X² = 3,0024 · df 5 · p = 0,6996", "Lolos", "teal")}
      {trow("ARCH-LM lag 1–20", "seluruh p < 0,05 (0,00017 – 0,00383)", "Efek ARCH ada", "gold")}
      {trow("Model mean awal (arima)", "MA(5) / ARIMA(0,0,5) · AIC total = −6.053,498", "Terbaik dari 10", "blue")}
    </div>"""), unsafe_allow_html=True)

    # Q-Q Plot Normalitas (langsung dari residual model MA(5) data latih)
    ma5_resid = get_ma5_residuals(hist.loc[hist.Split == "Train", "Return"])
    st.write("")
    st.markdown("#### Q-Q Plot Residual MA(5) (Uji Normalitas)")
    st.plotly_chart(make_qq_fig(ma5_resid), use_container_width=True, config={"displaylogo": False})
    st.caption("Penyimpangan titik di kedua ujung Q-Q plot residual MA(5) dari garis merah mengonfirmasi ketidaknormalan dan ekor tebal (fat tails), mendasari pemilihan distribusi Student-t.")

# ── Tab 2 ───────────────────────────────────────────────────────────────────
with t2:
    tr = hist.loc[hist.Split == "Train", "Return"]
    const = tr.std() if roll.Pred_Sigma.median() > 0.005 else tr.var()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roll.Date, y=roll.Actual_Vol_Proxy, name="Proksi volatilitas aktual", line=dict(color="#B8A9D9", width=1.1), hovertemplate="%{y:.6f}"))
    fig.add_trace(go.Scatter(x=roll.Date, y=roll.Pred_Sigma, name="Prediksi σ model", line=dict(color=BLUE, width=2.2), hovertemplate="%{y:.6f}"))
    fig.add_trace(go.Scatter(x=[roll.Date.min(), roll.Date.max()], y=[const, const], name="Variansi konstan", line=dict(color=AMBER, width=1.6, dash="dash"), hovertemplate="%{y:.6f}"))
    st.plotly_chart(style(fig, 430), use_container_width=True, config={"displaylogo": False})

    def mtable(title, rows):
        body = "".join(
            f'<tr class="{"best" if best else ""}"><td>{m}</td><td class="mono">{a}</td><td class="mono">{b}</td><td class="mono">{d}</td></tr>'
            for m, a, b, d, best in rows
        )
        return f'<div class="panel"><h4>{title}</h4><table class="tbl"><tr><th>Metrik</th><th>Model</th><th>Pembanding</th><th>Selisih</th></tr>{body}</table></div>'

    imp = lambda a, b: f"{(a - b) / b:+.2%}".replace(".", ",")
    a, b = st.columns(2)
    a.markdown(H(mtable("Return · pembanding rata-rata latih", [
        ("RMSE", f(RET["rmse"], 8), f(RET["rmse_b"], 8), imp(RET["rmse"], RET["rmse_b"]), True),
        ("MAE", f(RET["mae"], 8), "–", "–", False),
    ])), unsafe_allow_html=True)
    b.markdown(H(mtable("Volatilitas · pembanding variansi konstan", [
        ("RMSE", f(VOL["rmse"], 9), f(VOL["rmse_b"], 9), imp(VOL["rmse"], VOL["rmse_b"]), True),
        ("MAE", f(VOL["mae"], 9), "–", "–", False),
    ])), unsafe_allow_html=True)
    st.caption("Evaluasi 1-step rolling pada 291 data uji menggunakan model MA(5)–sGARCH(1,1) Student-t (parameter tetap dari data latih).")

# ── Tab 3 ───────────────────────────────────────────────────────────────────
with t3:
    L, R = st.columns([1.6, 1])
    xl = [f"T+{h}" for h in fc.Horizon]

    fs = go.Figure(go.Scatter(
        x=xl, y=fc.Forecast_Sigma,
        name="σ proyeksi",
        mode="lines+markers",
        line=dict(color=TEAL, width=2.5),
        marker=dict(size=7),
        hovertemplate="σ: %{y:.5f}<extra></extra>",
    ))
    fs.update_yaxes(tickformat=".4f")
    style(fs, 315).update_layout(
        title=dict(text="Proyeksi volatilitas (σ)", x=0.01, y=0.96, font=dict(size=15)),
        showlegend=True,
        legend=dict(orientation="h", y=1.06, yanchor="bottom", x=0.01, font=dict(color=NAVY)),
        margin=dict(l=16, r=16, t=68, b=24),
    )

    pos_y = [v if v >= 0 else None for v in fc.Forecast_Return]
    neg_y = [v if v < 0 else None for v in fc.Forecast_Return]
    fr = go.Figure()
    fr.add_trace(go.Bar(x=xl, y=pos_y, name="Return proyeksi (+)", marker_color=BLUE, hovertemplate="Return: %{y:.7f}<extra></extra>"))
    fr.add_trace(go.Bar(x=xl, y=neg_y, name="Return proyeksi (−)", marker_color=CORAL, hovertemplate="Return: %{y:.7f}<extra></extra>"))
    fr.update_yaxes(tickformat=".4f")
    style(fr, 315).update_layout(
        title=dict(text="Proyeksi return", x=0.01, y=0.96, font=dict(size=15)),
        barmode="overlay",
        showlegend=True,
        legend=dict(orientation="h", y=1.06, yanchor="bottom", x=0.01, font=dict(color=NAVY)),
        margin=dict(l=16, r=16, t=68, b=24),
    )

    L.plotly_chart(fs, use_container_width=True, config={"displaylogo": False})
    L.plotly_chart(fr, use_container_width=True, config={"displaylogo": False})

    fc_rows = "".join(
        f'<tr class="{"best" if int(row.Horizon) == 1 else ""}">'
        f'<td class="mono">T+{int(row.Horizon)}</td>'
        f'<td class="mono">{f(row.Forecast_Return, 7)}</td>'
        f'<td class="mono">{f(row.Forecast_Sigma, 5)}</td></tr>'
        for row in fc.itertuples()
    )
    R.markdown(H(f"""
    <div class="panel"><h4>Tabel Proyeksi 10 Hari Bursa</h4>
    <p class="note" style="font-size:.82rem;margin-bottom:10px">Hasil peramalan model MA(5)–sGARCH(1,1) Student-t pada data penuh.</p>
    <table class="tbl">
    <tr><th>Horizon</th><th>Return (Series)</th><th>Volatilitas (Sigma)</th></tr>
    {fc_rows}
    </table></div>"""), unsafe_allow_html=True)

# ── Tab 4 ───────────────────────────────────────────────────────────────────
with t4:
    L, R = st.columns([1.5, 1])
    rows = ""
    for n_, est, p in PARAMS:
        sig = p < 0.05
        w = min(-np.log10(max(p, 1e-6)), 6) / 6 * 100
        rows += (
            f'<tr><td class="mono">{n_}</td><td class="mono">{f(est, 6)}</td><td class="mono">{f(p, 6)}</td>'
            f'<td style="width:30%">{bar([(w, TEAL if sig else "#D9CDF0")])}</td>'
            f'<td><span class="badge b-{"teal" if sig else "mut"}">{stars(p)}</span></td></tr>'
        )
    garch_order_rows = "".join(
        f'<tr class="{"best" if best else ""}"><td>{m}</td><td class="mono">{f(aic, 6)}</td>'
        f'<td class="mono">{f(bic, 6)}</td><td class="mono">{f(sh, 6)}</td><td class="mono">{f(hq, 6)}</td></tr>'
        for m, aic, bic, sh, hq, best in GARCH_ORDER_COMP
    )
    L.markdown(H(f"""
    <div class="panel"><h4>Estimasi parameter MA(5)–sGARCH(1,1), Student-t (Optimal Parameters)</h4>
    <table class="tbl"><tr><th>Parameter</th><th>Estimasi</th><th>p-value</th><th>Kekuatan bukti (−log₁₀ p)</th><th>Sig.</th></tr>{rows}</table>
    <p class="note" style="font-size:.82rem;margin-top:12px">*** p&lt;0,01 · ** p&lt;0,05 · * p&lt;0,1 · ns tidak signifikan.
    Pada model konsisten <b>MA(5)–sGARCH(1,1)</b>, parameter signifikan meliputi <b>ma1</b>, <b>ma2</b>, <b>α₁</b> (p = 0,044403), <b>β₁</b> (p &lt; 0,001), dan <b>shape (ν = {f(NU, 4)})</b> (p = 0,000002).
    Persistensi volatilitas sangat tinggi: <b>α₁ + β₁ = {f(PERSIST, 6)}</b>.</p>
    <h4 style="margin-top:20px">Pemilihan orde GARCH (mean order MA(5))</h4>
    <table class="tbl"><tr><th>Orde GARCH</th><th>Akaike</th><th>Bayes (BIC)</th><th>Shibata</th><th>Hannan-Quinn</th></tr>{garch_order_rows}</table>
    <p class="note" style="font-size:.8rem;margin-top:8px"><b>sGARCH(1,1)</b> terpilih karena mencatat nilai paling rendah (paling negatif) pada keempat kriteria informasi: Akaike (−5,324557), Bayes (−5,280970), Shibata (−5,324704), dan Hannan-Quinn (−5,308111).</p></div>"""), unsafe_allow_html=True)

    info = "".join(f'<tr class="{"best" if "AIC" in k else ""}"><td>{k}</td><td class="mono">{f(v, d)}</td></tr>' for k, v, d in INFO)
    dg = "".join(trow(n_, f"{s} · {df} · p = {f(p, 4)}", "Lolos", "teal") + bar([(min(p / 0.05, 1) * 100, TEAL)]) for n_, s, df, p in DIAG)
    R.markdown(H(f"""
    <div class="panel"><h4>Kriteria informasi (model final · rugarch)</h4><table class="tbl">{info}</table>
    <h4 style="margin-top:20px">Diagnostik residual terstandarisasi (lag 10)</h4>{dg}
    <p class="note" style="font-size:.78rem;margin-top:8px">Bar penuh = p-value ≥ 0,05 (tidak ada sisa autokorelasi atau efek ARCH).</p></div>"""), unsafe_allow_html=True)

    with st.expander("Lihat 10 kandidat model ARMA awal (AIC total dari fungsi arima())"):
        arma_rows = "".join(
            f'<tr class="{"best" if best else ""}"><td>{m}</td><td class="mono">{f(aic, 3)}</td>'
            f'<td>{"Terbaik tahap awal" if best else "–"}</td></tr>'
            for m, aic, best in ARMA_INIT
        )
        st.markdown(H(f"""
        <table class="tbl"><tr><th>Model</th><th>AIC total (arima)</th><th>Keterangan</th></tr>{arma_rows}</table>
        """), unsafe_allow_html=True)
