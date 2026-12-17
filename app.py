import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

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
# Palet warna cerah & kontras tinggi (ColorHunt-friendly: Navy/Blue/Teal/Coral/Amber)
NAVY, BLUE, TEAL, CORAL, AMBER, SLATE = "#1E293B", "#2563EB", "#0D9488", "#E11D48", "#D97706", "#64748B"

# ── Hasil model final (Persis dari Output R) ────────────────────────────────
NU, ALPHA, BETA = 5.117663, 0.039854, 0.951214
PERSIST = ALPHA + BETA  # 0.991068
PARAMS = [  # (nama, estimasi, p-value)
    ("mu", -0.000090, 0.813821),
    ("ar1", -0.081273, 0.004408),
    ("ar2", -0.078671, 0.005760),
    ("omega", 0.000003, 0.798898),
    ("alpha1", 0.039854, 0.399188),
    ("beta1", 0.951214, 0.000000),
    ("shape (ν)", 5.117663, 0.000987),
]
INFO = [
    ("LogLikelihood", 3096.255, 3),
    ("AIC", -5.3263, 4),
    ("BIC", -5.2958, 4),
    ("Shibata", -5.3264, 4),
    ("Hannan-Quinn", -5.3148, 4),
]
DIAG = [
    ("Ljung-Box residual (z)", "X² = 14,401", "df 8", 0.07189),
    ("Ljung-Box kuadrat residual (z²)", "X² = 9,9746", "df 10", 0.4427),
    ("ARCH-LM (z)", "χ² = 12,159", "df 10", 0.2745),
]
RET = dict(rmse=0.03025468, mae=0.02060136, rmse_b=0.03045045)
VOL = dict(rmse=0.002837256, mae=0.001042381, rmse_b=0.002894227)

# Proyeksi 10 hari persis dari output `ramalTLKM` di R
FORECAST_R = pd.DataFrame({
    "Horizon": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Forecast_Return": [
        0.0001945, -0.0013925, -0.0001908, -0.0001509, -0.0002459,
        -0.0002425, -0.0002354, -0.0002362, -0.0002367, -0.0002366,
    ],
    "Forecast_Sigma": [
        0.02265, 0.02261, 0.02258, 0.02255, 0.02252,
        0.02249, 0.02246, 0.02243, 0.02241, 0.02238,
    ],
})

st.set_page_config(
    page_title="TLKM Volatility Lab | ARMA-GARCH",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Util ────────────────────────────────────────────────────────────────────
def H(s):
    return " ".join(l.strip() for l in s.splitlines())


def f(x, d=4):
    return f"{x:,.{d}f}".translate(str.maketrans(",.", ".,"))


def rp(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "ns"


def bar(parts):
    return (
        '<div class="bar">'
        + "".join(f'<i style="width:{p:.2f}%;background:{c}"></i>' for p, c in parts)
        + "</div>"
    )


def kpi(lbl, val, sub, badge, kind, bars, accent=""):
    return (
        f'<div class="panel kpi {accent}">'
        f'<div class="kpi-top"><div class="lbl">{lbl}</div><div class="val">{val}</div>'
        f'<div class="sub mono">{sub}</div></div>'
        f'<div class="kpi-foot"><div class="bars-wrap">{bars}</div>'
        f'<span class="badge b-{kind}">{badge}</span></div></div>'
    )


def trow(title, detail, verdict, kind):
    return (
        f'<div class="trow"><div><div class="tt">{title}</div>'
        f'<div class="td mono">{detail}</div></div>'
        f'<span class="badge b-{kind}">{verdict}</span></div>'
    )


def style(fig, h=480):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=h,
        margin=dict(l=16, r=16, t=36, b=16),
        hovermode="x unified",
        separators=",.",
        font=dict(family="Inter", color="#1E293B"),
        legend=dict(orientation="h", y=1.11, x=0, font=dict(color="#1E293B")),
        hoverlabel=dict(font_family="JetBrains Mono", bgcolor="#0F172A", font_color="#F8FAFC"),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color="#334155"))
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color="#334155"))
    return fig


# ── CSS (Tema Terang / Cerah + Tinggi Ke-4 Kotak KPI Sama Rata) ─────────────
st.markdown(H("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{
  --line:#E2E8F0;
  --mut:#475569;
  --txt:#0F172A;
  --bg:#F4F7FB;
  --card:#FFFFFF;
  --accent:#2563EB;
}
.stApp{background:var(--bg)!important;color:var(--txt)!important;font-family:'Inter',sans-serif}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stToolbarActions"]{display:none!important}
header[data-testid="stHeader"]{background:transparent!important}
.block-container{padding-top:1.8rem;max-width:1380px}

/* Sidebar cerah & kontras jelas */
[data-testid="stSidebar"]{background:#FFFFFF!important;border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:#0F172A!important}
[data-testid="stSidebar"] .stCaption,[data-testid="stSidebar"] small{color:#475569!important}
[data-testid="stSidebar"] input{background:#F8FAFC!important;color:#0F172A!important;border:1px solid #CBD5E1!important}
[data-testid="stSidebar"] button{background:#F1F5F9!important;color:#0F172A!important;border:1px solid #CBD5E1!important}

h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.01em;color:#0F172A!important}
.mono{font-family:'JetBrains Mono',monospace;font-variant-numeric:tabular-nums}

/* Panel & KPI Grid: tinggi dikunci sama rata */
.panel{
  background:var(--card);
  border:1px solid var(--line);
  border-radius:14px;
  padding:18px 20px;
  box-shadow:0 2px 8px rgba(15,23,42,.04);
  box-sizing:border-box;
  height:100%;
}
.kpi{
  display:flex;
  flex-direction:column;
  justify-content:space-between;
  height:220px;
}
.kpi.blue{border-top:4px solid #2563EB}
.kpi.teal{border-top:4px solid #0D9488}
.kpi.amber{border-top:4px solid #D97706}
.kpi.coral{border-top:4px solid #E11D48}
.kpi .lbl{color:#475569;font-size:.83rem;font-weight:600;margin-bottom:8px}
.kpi .val{font-family:'JetBrains Mono',monospace;font-size:1.48rem;font-weight:700;color:#0F172A;white-space:nowrap;line-height:1.25;margin-bottom:6px}
.kpi .sub{color:#475569;font-size:.76rem;line-height:1.45;min-height:34px}
.kpi-foot{margin-top:auto}
.bars-wrap{margin:10px 0 12px}

.hero h1{font-size:2.35rem;font-weight:700;margin:0;line-height:1.15;color:#0F172A}
.hero p{color:#334155;max-width:68ch;margin:.45rem 0 .9rem;line-height:1.55;font-size:.96rem}
.meta{display:flex;flex-wrap:wrap;gap:0;margin-bottom:1.25rem}
.meta span{font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#334155;padding:0 12px;border-left:1px solid #CBD5E1}
.meta span:first-child{padding-left:0;border-left:none}

.badge{display:inline-block;padding:3px 11px;border-radius:999px;font-size:.72rem;font-weight:600;font-family:'JetBrains Mono',monospace;white-space:nowrap}
.b-gold{color:#92400E;background:#FEF3C7;border:1px solid #F59E0B}
.b-teal{color:#0F766E;background:#CCFBF1;border:1px solid #14B8A6}
.b-coral{color:#9F1239;background:#FFE4E6;border:1px solid #F43F5E}
.b-blue{color:#1D4ED8;background:#DBEAFE;border:1px solid #60A5FA}
.b-mut{color:#475569;background:#F1F5F9;border:1px solid #CBD5E1}

.bar{height:7px;border-radius:4px;background:#E2E8F0;overflow:hidden;display:flex;margin:4px 0}
.bar i{display:block;height:100%}
.trow{display:flex;justify-content:space-between;gap:12px;align-items:flex-start;padding:11px 0;border-bottom:1px solid var(--line)}
.trow:last-child{border-bottom:none}
.tt{font-weight:600;font-size:.9rem;color:#0F172A}.td{color:#475569;font-size:.76rem;margin-top:3px}
.note{color:#334155;font-size:.88rem;line-height:1.6}
.panel h4{margin:0 0 .6rem;font-size:1.02rem;color:#0F172A}
.tbl{width:100%;border-collapse:collapse}
.tbl th{text-align:left;color:#475569;font-weight:600;font-size:.78rem;padding:8px 6px;border-bottom:2px solid #E2E8F0;background:#F8FAFC}
.tbl td{padding:9px 6px;border-bottom:1px solid var(--line);font-size:.86rem;color:#0F172A}
.tbl tr.best td{background:#EFF6FF}
.bigvar{font-family:'JetBrains Mono',monospace;font-size:1.95rem;font-weight:700;color:#E11D48;margin:.3rem 0}

/* Tabs kontras tinggi */
.stTabs [data-baseweb="tab-list"]{gap:10px;border-bottom:1px solid #CBD5E1}
.stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] p{font-family:'Space Grotesk',sans-serif;color:#475569!important;background:transparent;font-weight:600}
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p{color:#1D4ED8!important;font-weight:700}
.stTabs [data-baseweb="tab-highlight"]{background:#2563EB!important}
[data-testid="stAlert"] p{color:#0F172A!important}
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
    # Simple return persis seperti di R: diff(Close) / head(Close, -1)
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
    h[0] = 3e-6 / (1 - PERSIST)
    for i in range(1, n):
        h[i] = 3e-6 + ALPHA * r[i - 1] ** 2 + BETA * h[i - 1]
    nt = int(n * 0.8)
    return pd.DataFrame({
        "Date": test["Date"],
        "Actual_Return": test["Return"],
        "Pred_Return": -0.00009,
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
    st.markdown("### TLKM Volatility Lab")
    st.markdown(H('<span class="badge b-teal">Data Terhubung · GitHub</span>'), unsafe_allow_html=True)
    st.caption(
        " · ".join(f"{n}: {src[k]}" for k, n in (("hist", "Historis"), ("roll", "Evaluasi"), ("fc", "Proyeksi")))
    )
    st.divider()
    opt = st.radio("Rentang data", ["Semua", "Train 80%", "Test 20%"])
    st.divider()
    st.markdown("**Simulator risiko**")
    nominal = st.number_input("Nominal investasi (Rp)", min_value=1_000_000, value=100_000_000, step=10_000_000)
    conf = st.radio("Tingkat kepercayaan VaR", [0.95, 0.99], format_func=lambda x: f"{x:.0%}", horizontal=True)

# ── Hero + KPI ──────────────────────────────────────────────────────────────
st.markdown(H("""
<div class="hero"><h1>TLKM Volatility Lab</h1>
<p>Pemodelan volatilitas saham PT Telkom Indonesia Tbk dengan pendekatan ARMA–ARCH/GARCH:
dari bukti volatility clustering hingga proyeksi risiko harian.</p>
<div class="meta"><span>TLKM.JK</span><span>Yahoo Finance</span><span>26 Nov 2020 – 8 Des 2026</span>
<span>1.451 observasi</span><span>Latih 1.160</span><span>Uji 291</span></div></div>
"""), unsafe_allow_html=True)

gain = (VOL["rmse_b"] - VOL["rmse"]) / VOL["rmse_b"]
c = st.columns(4)
c[0].markdown(H(kpi(
    "Persistensi volatilitas",
    f(PERSIST, 4),
    f"α₁ {f(ALPHA, 4)} + β₁ {f(BETA, 4)} · half-life ≈ {half_life:.0f} hari",
    "Sangat persisten",
    "teal",
    bar([(ALPHA / PERSIST * 100, AMBER), (BETA / PERSIST * 100, TEAL)]),
    "teal",
)), unsafe_allow_html=True)
c[1].markdown(H(kpi(
    "Model terbaik & tail shape",
    f"AIC {f(-5.3263, 4)}",
    f"AR(2)–sGARCH(1,1) · ν = {f(NU, 2)} (ekor tebal)",
    "Student-t",
    "gold",
    bar([(NU / 30 * 100, AMBER)]),
    "amber",
)), unsafe_allow_html=True)
c[2].markdown(H(kpi(
    "Akurasi volatilitas (RMSE)",
    f(VOL["rmse"], 6),
    f"vs variansi konstan {f(VOL['rmse_b'], 6)}",
    f"−{gain:.2%} error".replace(".", ","),
    "blue",
    bar([(VOL["rmse"] / VOL["rmse_b"] * 100, BLUE)]) + bar([(100, "#CBD5E1")]),
    "blue",
)), unsafe_allow_html=True)
c[3].markdown(H(kpi(
    "Proyeksi risiko harian T+1",
    f"σ {f(s1, 5)}",
    f"T+10: {f(s10, 5)} ({(s10 / s1 - 1):+.1%})".replace(".", ","),
    f"≈ {f(s1 * 100, 2)}% per hari",
    "coral",
    bar([(100, CORAL)]) + bar([(s10 / s1 * 100, "#FDA4AF")]),
    "coral",
)), unsafe_allow_html=True)
st.write("")

t1, t2, t3, t4 = st.tabs([
    "Dinamika pasar",
    "Evaluasi 1-step rolling",
    "Proyeksi & simulator VaR",
    "Lab parameter & diagnostik",
])

# ── Tab 1 ───────────────────────────────────────────────────────────────────
with t1:
    L, R = st.columns([2.2, 1])
    sd = hist.loc[hist.Split == "Train", "Return"].std()
    view = hist if opt == "Semua" else hist[hist.Split == opt.split()[0]]
    ext = view[view.Return.abs() > 3 * sd]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.08,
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
    L.plotly_chart(style(fig, 540), config={"displaylogo": False})
    R.markdown(H(f"""
    <div class="panel"><h4>Temuan utama</h4>
    <p class="note">Return TLKM bergerombol: periode tenang dan bergejolak datang berkelompok, dan {len(ext)} hari pada rentang
    ini melewati 3σ data latih (titik merah). Ekor distribusi lebih tebal dari normal, sehingga volatilitas dimodelkan
    dengan GARCH berdistribusi Student-t.</p>
    {trow("Uji ADF", "Dickey-Fuller = −11,115 · lag 10 · p = 0,01", "Stasioner", "teal")}
    {trow("Shapiro-Wilk", "W = 0,97798 · p = 2,75e-12", "Tidak normal", "coral")}
    {trow("ARCH-LM lag 1–20", "seluruh p < 0,05", "Efek ARCH ada", "gold")}
    {trow("Model mean awal", "MA(5) · AIC = −6.053,498 · p = 0,6996", "Terbaik dari 10", "blue")}
    </div>"""), unsafe_allow_html=True)

# ── Tab 2 ───────────────────────────────────────────────────────────────────
with t2:
    tr = hist.loc[hist.Split == "Train", "Return"]
    const = tr.std() if roll.Pred_Sigma.median() > 0.005 else tr.var()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roll.Date, y=roll.Actual_Vol_Proxy, name="Proksi volatilitas aktual", line=dict(color="#94A3B8", width=1.1), hovertemplate="%{y:.6f}"))
    fig.add_trace(go.Scatter(x=roll.Date, y=roll.Pred_Sigma, name="Prediksi σ model", line=dict(color=BLUE, width=2.2), hovertemplate="%{y:.6f}"))
    fig.add_trace(go.Scatter(x=[roll.Date.min(), roll.Date.max()], y=[const, const], name="Variansi konstan", line=dict(color=AMBER, width=1.6, dash="dash"), hovertemplate="%{y:.6f}"))
    st.plotly_chart(style(fig, 430), config={"displaylogo": False})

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
    st.caption("Evaluasi 1-step rolling pada 291 data uji (parameter tetap dari data latih). Metrik di atas persis sesuai output R.")

# ── Tab 3 ───────────────────────────────────────────────────────────────────
with t3:
    L, R = st.columns([1.6, 1])
    hz = st.slider("Horizon (hari bursa)", 1, 10, 1, format="T+%d")
    sel = fc[fc.Horizon == hz].iloc[0]
    sub = fc[fc.Horizon <= hz]
    q = stats.t.ppf(conf, NU) * np.sqrt((NU - 2) / NU)
    qn = stats.norm.ppf(conf)
    var_day = nominal * (q * sel.Forecast_Sigma - sel.Forecast_Return)
    var_norm = nominal * (qn * sel.Forecast_Sigma - sel.Forecast_Return)
    var_cum = nominal * (q * np.sqrt((sub.Forecast_Sigma ** 2).sum()) - sub.Forecast_Return.sum())

    xl = [f"T+{h}" for h in fc.Horizon]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.09, subplot_titles=("Proyeksi σ", "Proyeksi return"))
    fig.add_trace(go.Scatter(x=xl, y=fc.Forecast_Sigma, name="σ proyeksi", mode="lines+markers", line=dict(color=TEAL, width=2.5), hovertemplate="%{y:.5f}"), 1, 1)
    fig.add_trace(go.Scatter(x=[f"T+{hz}"], y=[sel.Forecast_Sigma], name="Horizon dipilih", mode="markers", marker=dict(color=CORAL, size=13, line=dict(color="#FFFFFF", width=2)), hovertemplate="%{y:.5f}"), 1, 1)
    fig.add_trace(go.Bar(x=xl, y=fc.Forecast_Return, name="Return proyeksi", marker_color=BLUE, hovertemplate="%{y:.7f}"), 2, 1)
    fig.update_yaxes(tickformat=".4f", row=1, col=1)
    L.plotly_chart(style(fig, 490), config={"displaylogo": False})
    R.markdown(H(f"""
    <div class="panel"><h4>Value-at-Risk · T+{hz} · {conf:.0%}</h4>
    <div class="td mono">Kerugian maksimum 1 hari pada T+{hz}</div>
    <div class="bigvar">{rp(var_day)}</div>
    <span class="badge b-coral">{f(var_day / nominal * 100, 2)}% dari nominal</span>
    <table class="tbl" style="margin-top:14px">
    <tr><td>σ T+{hz}</td><td class="mono">{f(sel.Forecast_Sigma, 5)}</td></tr>
    <tr><td>Kuantil Student-t (ν = {f(NU, 2)}, var = 1)</td><td class="mono">{f(q, 4)}</td></tr>
    <tr><td>Kuantil normal</td><td class="mono">{f(qn, 4)}</td></tr>
    <tr><td>VaR bila diasumsikan normal</td><td class="mono">{rp(var_norm)}</td></tr>
    <tr class="best"><td>VaR kumulatif T+1 s.d. T+{hz}</td><td class="mono">{rp(var_cum)}</td></tr></table>
    <p class="note" style="font-size:.78rem;margin-top:10px">Angka proyeksi return dan σ diambil persis dari output <code>ramalTLKM</code> di R.</p></div>"""), unsafe_allow_html=True)

# ── Tab 4 ───────────────────────────────────────────────────────────────────
with t4:
    L, R = st.columns([1.5, 1])
    rows = ""
    for n_, est, p in PARAMS:
        sig = p < 0.05
        w = min(-np.log10(max(p, 1e-6)), 6) / 6 * 100
        rows += (
            f'<tr><td class="mono">{n_}</td><td class="mono">{f(est, 6)}</td><td class="mono">{f(p, 6)}</td>'
            f'<td style="width:32%">{bar([(w, TEAL if sig else "#CBD5E1")])}</td>'
            f'<td><span class="badge b-{"teal" if sig else "mut"}">{stars(p)}</span></td></tr>'
        )
    L.markdown(H(f"""
    <div class="panel"><h4>Estimasi parameter AR(2)–sGARCH(1,1), Student-t</h4>
    <table class="tbl"><tr><th>Parameter</th><th>Estimasi</th><th>p-value</th><th>Kekuatan bukti (−log₁₀ p)</th><th>Sig.</th></tr>{rows}</table>
    <p class="note" style="font-size:.82rem;margin-top:12px">*** p&lt;0,01 · ** p&lt;0,05 · * p&lt;0,1 · ns tidak signifikan.
    ω dan α₁ tidak signifikan secara individual; dinamika volatilitas ditopang β₁ (p &lt; 0,001), dengan
    α₁ + β₁ = {f(PERSIST, 6)}. Ekor tebal terkonfirmasi oleh ν = {f(NU, 4)} (p = 0,000987).</p></div>"""), unsafe_allow_html=True)
    info = "".join(f'<tr class="{"best" if k == "AIC" else ""}"><td>{k}</td><td class="mono">{f(v, d)}</td></tr>' for k, v, d in INFO)
    dg = "".join(trow(n_, f"{s} · {df} · p = {f(p, 4)}", "Lolos", "teal") + bar([(min(p / 0.05, 1) * 100, TEAL)]) for n_, s, df, p in DIAG)
    R.markdown(H(f"""
    <div class="panel"><h4>Kriteria informasi</h4><table class="tbl">{info}</table>
    <h4 style="margin-top:20px">Diagnostik residual terstandarisasi (lag 10)</h4>{dg}
    <p class="note" style="font-size:.78rem;margin-top:8px">Bar penuh = p-value ≥ 0,05 (tidak ada sisa autokorelasi atau efek ARCH).</p></div>"""), unsafe_allow_html=True)
