import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

# ── Konfigurasi ─────────────────────────────────────────────────────────────
# Contoh: "https://raw.githubusercontent.com/<user>/<repo>/main/data"
GITHUB_RAW_BASE = ""
XLSX_NAME = "data_saham_TLKM.xlsx"  # OHLCV mentah; Return (log) & Split dihitung otomatis
FILES = {"hist": "tlkm_historical.csv", "roll": "tlkm_rolling_eval.csv", "fc": "tlkm_forecast_10d.csv"}
REQ = {
    "hist": {"Date", "Close", "Return", "Split"},
    "roll": {"Date", "Actual_Return", "Pred_Return", "Actual_Vol_Proxy", "Pred_Sigma"},
    "fc": {"Horizon", "Forecast_Return", "Forecast_Sigma"},
}
GOLD, TEAL, CORAL, SLATE = "#D4AF37", "#2DD4BF", "#F43F5E", "#94A3B8"

# ── Hasil model final (dari penelitian) ─────────────────────────────────────
NU, ALPHA, BETA, PERSIST = 5.117663, 0.039854, 0.951214, 0.991068
PARAMS = [  # (nama, estimasi, p-value)
    ("mu", -0.000090, 0.813821), ("ar1", -0.081273, 0.004408), ("ar2", -0.078671, 0.005760),
    ("omega", 0.000003, 0.798898), ("alpha1", 0.039854, 0.399188), ("beta1", 0.951214, 0.0),
    ("shape (ν)", 5.117663, 0.000987),
]
INFO = [("LogLikelihood", 3096.255, 3), ("AIC", -5.3263, 4), ("BIC", -5.2958, 4),
        ("Shibata", -5.3264, 4), ("Hannan-Quinn", -5.3148, 4)]
DIAG = [("Ljung-Box residual (z)", "X² = 14,401", "df 8", 0.07189),
        ("Ljung-Box kuadrat residual (z²)", "X² = 9,9746", "df 10", 0.4427),
        ("ARCH-LM (z)", "χ² = 12,159", "df 10", 0.2745)]
RET = dict(rmse=0.03025468, mae=0.02060136, rmse_b=0.03045045)
VOL = dict(rmse=0.002837256, mae=0.001042381, rmse_b=0.002894227)

st.set_page_config(page_title="TLKM Volatility Lab | ARMA-GARCH", layout="wide", initial_sidebar_state="expanded")


# ── Util ────────────────────────────────────────────────────────────────────
def H(s):  # kompres HTML agar tidak dianggap code-block oleh markdown
    return " ".join(l.strip() for l in s.splitlines())


def f(x, d=4):  # format angka gaya Indonesia
    return f"{x:,.{d}f}".translate(str.maketrans(",.", ".,"))


def rp(x):
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else "ns"


def bar(parts):
    return '<div class="bar">' + "".join(f'<i style="width:{p:.2f}%;background:{c}"></i>' for p, c in parts) + "</div>"


def kpi(lbl, val, sub, badge, kind, bars, accent=""):
    return (f'<div class="panel kpi {accent}"><div class="lbl">{lbl}</div><div class="val">{val}</div>'
            f'<div class="sub mono">{sub}</div><div style="margin:14px 0 12px">{bars}</div>'
            f'<span class="badge b-{kind}">{badge}</span></div>')


def trow(title, detail, verdict, kind):
    return (f'<div class="trow"><div><div class="tt">{title}</div><div class="td mono">{detail}</div></div>'
            f'<span class="badge b-{kind}">{verdict}</span></div>')


def style(fig, h=480):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
        margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified", separators=",.",
        font=dict(family="Inter", color="#C9D1E0"), legend=dict(orientation="h", y=1.1, x=0),
        hoverlabel=dict(font_family="JetBrains Mono", bgcolor="#121826"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,.05)", zeroline=False)
    return fig


# ── CSS ─────────────────────────────────────────────────────────────────────
st.markdown(H("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');
:root{--line:rgba(255,255,255,.08);--mut:#8A94A7;--txt:#E6EAF2}
.stApp{background:#0B0F17;color:var(--txt);font-family:'Inter',sans-serif}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stToolbarActions"]{display:none!important}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.2rem;max-width:1400px}
[data-testid="stSidebar"]{background:#0E1320;border-right:1px solid var(--line)}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;letter-spacing:-.01em;color:var(--txt)}
.mono{font-family:'JetBrains Mono',monospace;font-variant-numeric:tabular-nums}
.panel{background:#121826;border:1px solid var(--line);border-radius:12px;padding:18px 20px;height:100%}
.hero h1{font-size:2.6rem;font-weight:700;margin:0;line-height:1.1}
.hero p{color:var(--mut);max-width:62ch;margin:.5rem 0 1rem;line-height:1.55}
.meta{display:flex;flex-wrap:wrap;gap:0;margin-bottom:1.4rem}
.meta span{font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#B6BFD0;padding:0 14px;border-left:1px solid var(--line)}
.meta span:first-child{padding-left:0;border-left:none}
.kpi.gold{border-color:rgba(212,175,55,.45)}
.kpi .lbl{color:var(--mut);font-size:.84rem}
.kpi .val{font-family:'JetBrains Mono',monospace;font-size:2rem;font-weight:600;margin:.35rem 0 .15rem}
.kpi .sub{color:#B6BFD0;font-size:.78rem}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.72rem;font-family:'JetBrains Mono',monospace}
.b-gold{color:#D4AF37;background:rgba(212,175,55,.12);border:1px solid rgba(212,175,55,.35)}
.b-teal{color:#2DD4BF;background:rgba(45,212,191,.1);border:1px solid rgba(45,212,191,.35)}
.b-coral{color:#F43F5E;background:rgba(244,63,94,.1);border:1px solid rgba(244,63,94,.35)}
.b-mut{color:#8A94A7;background:rgba(255,255,255,.04);border:1px solid var(--line)}
.bar{height:6px;border-radius:3px;background:rgba(255,255,255,.07);overflow:hidden;display:flex;margin:3px 0}
.bar i{display:block;height:100%}
.trow{display:flex;justify-content:space-between;gap:12px;align-items:flex-start;padding:12px 0;border-bottom:1px solid var(--line)}
.trow:last-child{border-bottom:none}
.tt{font-weight:600;font-size:.92rem}.td{color:var(--mut);font-size:.76rem;margin-top:3px}
.note{color:#B6BFD0;font-size:.9rem;line-height:1.6;max-width:70ch}
.panel h4{margin:0 0 .6rem;font-size:1.05rem}
.tbl{width:100%;border-collapse:collapse}
.tbl th{text-align:left;color:var(--mut);font-weight:500;font-size:.78rem;padding:6px;border-bottom:1px solid var(--line)}
.tbl td{padding:10px 6px;border-bottom:1px solid var(--line);font-size:.88rem}
.tbl tr.best td{background:rgba(212,175,55,.06)}
.bigvar{font-family:'JetBrains Mono',monospace;font-size:2.1rem;font-weight:600;color:#F43F5E;margin:.3rem 0}
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{font-family:'Space Grotesk',sans-serif;color:#8A94A7;background:transparent}
.stTabs [aria-selected="true"]{color:#D4AF37}
.stTabs [data-baseweb="tab-highlight"]{background:#D4AF37}
</style>
"""), unsafe_allow_html=True)


# ── Data ────────────────────────────────────────────────────────────────────
@st.cache_data
def fallback():
    """Data ilustratif (simulasi GARCH-t dengan parameter final) untuk mode ringkas."""
    rng = np.random.default_rng(42)
    n, nt = 1451, 1160
    dates = pd.bdate_range("2020-11-26", "2026-12-08")
    dates = dates[np.linspace(0, len(dates) - 1, n).astype(int)]
    z = rng.standard_t(NU, n) * np.sqrt((NU - 2) / NU)
    h, r = np.empty(n), np.empty(n)
    h[0] = 3e-6 / (1 - PERSIST)
    for i in range(n):
        if i:
            h[i] = 3e-6 + ALPHA * r[i - 1] ** 2 + BETA * h[i - 1]
        r[i] = np.sqrt(h[i]) * z[i]
    hist = pd.DataFrame({"Date": dates, "Close": 3500 * np.exp(np.cumsum(r)), "Return": r,
                         "Split": ["Train"] * nt + ["Test"] * (n - nt)})
    roll = pd.DataFrame({"Date": dates[nt:], "Actual_Return": r[nt:], "Pred_Return": -0.00009,
                         "Actual_Vol_Proxy": np.abs(r[nt:]), "Pred_Sigma": np.sqrt(h[nt:])})
    hz, s1, s10, rho = np.arange(1, 11), 0.02265, 0.02238, PERSIST
    sig = s1 + (s10 - s1) * (1 - rho ** (hz - 1)) / (1 - rho ** 9)
    mu, ar1, ar2 = -0.00009, -0.081273, -0.078671
    ret = [0.0001945]
    for k in range(1, 10):
        ret.append(mu + ar1 * (ret[-1] - mu) + (ar2 * (ret[-2] - mu) if k > 1 else 0))
    return {"hist": hist, "roll": roll, "fc": pd.DataFrame({"Horizon": hz, "Forecast_Return": ret, "Forecast_Sigma": sig})}


@st.cache_data(ttl=3600, show_spinner=False)
def fetch(url):
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def normalize(base):
    base = base.strip().split("?")[0].rstrip("/")
    base = re.sub(r"/[^/]+\.(xlsx|csv)$", "", base)
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)(?:/(?:blob|tree|raw)/(.+))?$", base)
    return f"https://raw.githubusercontent.com/{m[1]}/{m[2]}/{m[3] or 'main'}" if m else base


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bytes(url):
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    return r.content


def from_xlsx(raw):
    d = pd.read_excel(raw, sheet_name=0)
    cols = {str(c).strip().lower(): c for c in d.columns}
    date = next((cols[k] for k in ("date", "tanggal", "datetime", "index", "price", "unnamed: 0") if k in cols), None)
    close = next((c for k, c in cols.items() if k == "close" or k.endswith(".close")), None)
    if date is None or close is None:
        raise ValueError(f"Kolom Date/Close tidak ada. Kolom di file: {list(d.columns)}")
    d = pd.DataFrame({"Date": pd.to_datetime(d[date], errors="coerce"),
                      "Close": pd.to_numeric(d[close], errors="coerce")}).dropna()
    d["Date"] = d["Date"].dt.normalize()
    d = d.sort_values("Date").reset_index(drop=True)
    d["Return"] = np.log(d["Close"]).diff()
    d = d.dropna(subset=["Return"]).reset_index(drop=True)
    d["Split"] = np.where(d.index < int(len(d) * 0.8), "Train", "Test")  # 1.451 -> 1.160 latih / 291 uji
    return d


def load_xlsx(base):
    here = Path(__file__).parent
    srcs = [(str(p), p.read_bytes) for p in (here / XLSX_NAME, here / "data" / XLSX_NAME)]
    if base:
        url = f"{base}/{XLSX_NAME}"
        srcs.insert(0, (url, lambda: fetch_bytes(url)))
    errors = []
    for name, get in srcs:
        try:
            return from_xlsx(io.BytesIO(get()))
        except Exception as e:
            errors.append(f"- {name}: {type(e).__name__}: {e}")
    st.error("File xlsx gagal dibaca:\n" + "\n".join(errors))
    return None


def load(base):
    fb, out, failed, src = fallback(), {}, [], {}
    for k, fn in FILES.items():
        d, src[k] = None, "CSV"
        try:
            if base:
                d = fetch(f"{base}/{fn}")
                d = d if REQ[k] <= set(d.columns) else None
        except Exception:
            d = None
        if d is None and k == "hist":
            d, src[k] = load_xlsx(base), "xlsx"
        if d is None:
            d, src[k] = fb[k].copy(), "fallback"
            failed.append(fn)
        out[k] = d
    for k in ("hist", "roll"):
        out[k]["Date"] = pd.to_datetime(out[k]["Date"])
    out["fc"]["Horizon"] = out["fc"]["Horizon"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    out["fc"] = out["fc"].sort_values("Horizon").reset_index(drop=True)
    return out, failed, src


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### TLKM Volatility Lab")
    base = normalize(st.text_input("URL GitHub Raw (folder CSV)", GITHUB_RAW_BASE,
                                   placeholder="https://raw.githubusercontent.com/user/repo/main/data"))
    data, failed, src = load(base)
    if failed:
        st.markdown(H('<span class="badge b-coral">Summary Fallback Mode</span>'), unsafe_allow_html=True)
    else:
        st.markdown(H('<span class="badge b-teal">Live GitHub CSV</span>'), unsafe_allow_html=True)
    st.caption(" · ".join(f"{n}: {'ilustratif' if src[k] == 'fallback' else src[k]}"
                          for k, n in (("hist", "Historis"), ("roll", "Evaluasi"), ("fc", "Proyeksi"))))
    st.divider()
    opt = st.radio("Rentang data", ["Semua", "Train 80%", "Test 20%"])
    st.divider()
    st.markdown("**Simulator risiko**")
    nominal = st.number_input("Nominal investasi (Rp)", min_value=1_000_000, value=100_000_000, step=10_000_000)
    conf = st.radio("Tingkat kepercayaan VaR", [0.95, 0.99], format_func=lambda x: f"{x:.0%}", horizontal=True)

hist, roll, fc = data["hist"], data["roll"], data["fc"]
s1, s10 = fc.Forecast_Sigma.iloc[0], fc.Forecast_Sigma.iloc[-1]
half_life = np.log(.5) / np.log(PERSIST)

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
c[0].markdown(H(kpi("Persistensi volatilitas", f(PERSIST), f"α₁ {f(ALPHA)} + β₁ {f(BETA)} · half-life ≈ {half_life:.0f} hari",
                    "Sangat persisten", "teal", bar([(ALPHA / PERSIST * 100, GOLD), (BETA / PERSIST * 100, TEAL)]))), unsafe_allow_html=True)
c[1].markdown(H(kpi("Model terbaik & tail shape", f"AIC {f(-5.3263)}", f"AR(2)–sGARCH(1,1) · ν = {f(NU, 2)}",
                    "Student-t", "gold", bar([(NU / 30 * 100, GOLD)]) + '<div class="sub mono" style="font-size:.7rem;color:#8A94A7">ν pada skala 0–30 (30 ≈ normal)</div>', "gold")), unsafe_allow_html=True)
c[2].markdown(H(kpi("Keunggulan akurasi volatilitas", f"RMSE {f(VOL['rmse'], 6)}", f"vs variansi konstan {f(VOL['rmse_b'], 6)}",
                    f"−{gain:.2%} error".replace(".", ","), "teal",
                    bar([(VOL["rmse"] / VOL["rmse_b"] * 100, TEAL)]) + bar([(100, "#475569")]))), unsafe_allow_html=True)
c[3].markdown(H(kpi("Proyeksi risiko harian T+1", f"σ {f(s1, 5)}", f"T+10: {f(s10, 5)} ({(s10 / s1 - 1):+.1%})".replace(".", ","),
                    f"≈ {f(s1 * 100, 2)}% per hari", "coral",
                    bar([(s1 / s1 * 100, CORAL)]) + bar([(s10 / s1 * 100, "#7F2A3F")]))), unsafe_allow_html=True)
st.write("")

t1, t2, t3, t4 = st.tabs(["Dinamika pasar", "Evaluasi 1-step rolling", "Proyeksi & simulator VaR", "Lab parameter & diagnostik"])

# ── Tab 1 ───────────────────────────────────────────────────────────────────
with t1:
    L, R = st.columns([2.2, 1])
    sd = hist.loc[hist.Split == "Train", "Return"].std()
    view = hist if opt == "Semua" else hist[hist.Split == opt.split()[0]]
    ext = view[view.Return.abs() > 3 * sd]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.5, .5], vertical_spacing=.06,
                        subplot_titles=("Harga penutupan (Rp)", "Return harian"))
    fig.add_trace(go.Scatter(x=view.Date, y=view.Close, name="Close", line=dict(color="#CBD5E1", width=1.4),
                             hovertemplate="%{y:,.0f}"), 1, 1)
    fig.add_trace(go.Scatter(x=view.Date, y=view.Return, name="Return", line=dict(color=TEAL, width=1),
                             hovertemplate="%{y:.4f}"), 2, 1)
    fig.add_trace(go.Scatter(x=ext.Date, y=ext.Return, mode="markers", name="Guncangan ekstrem (|r| > 3σ)",
                             marker=dict(color=CORAL, size=6), hovertemplate="%{y:.4f}"), 2, 1)
    test = view[view.Split == "Test"]
    if len(test):
        for rw in (1, 2):
            label = dict(annotation_text="Data uji", annotation_position="top left",
                         annotation_font_color=GOLD) if rw == 1 else {}
            fig.add_vrect(x0=test.Date.min(), x1=test.Date.max(), fillcolor=GOLD,
                          opacity=.07, line_width=0, row=rw, col=1, **label)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    L.plotly_chart(style(fig, 560), config={"displaylogo": False})
    R.markdown(H(f"""
    <div class="panel"><h4>Temuan utama</h4>
    <p class="note">Return TLKM bergerombol: periode tenang dan bergejolak datang berkelompok, dan {len(ext)} hari pada rentang
    ini melewati 3σ data latih (titik merah). Ekor distribusi lebih tebal dari normal, sehingga volatilitas dimodelkan
    dengan GARCH berdistribusi Student-t.</p>
    {trow("Uji ADF", "Dickey-Fuller = −11,115 · lag 10 · p = 0,01", "Stasioner", "teal")}
    {trow("Shapiro-Wilk", "W = 0,97798 · p = 2,75e-12", "Tidak normal", "coral")}
    {trow("ARCH-LM lag 1–20", "seluruh p < 0,05", "Efek ARCH ada", "gold")}
    {trow("Model mean awal", "MA(5) · AIC = −6.053,498 · Ljung-Box p = 0,6996", "Terbaik dari 10", "gold")}
    </div>"""), unsafe_allow_html=True)

# ── Tab 2 ───────────────────────────────────────────────────────────────────
with t2:
    if src["roll"] == "fallback":
        st.info("Data evaluasi belum dimuat: grafik ini ilustratif. Push `tlkm_rolling_eval.csv` hasil model (R/rugarch) ke folder yang sama.")
    tr = hist.loc[hist.Split == "Train", "Return"]
    const = tr.std() if roll.Pred_Sigma.median() > 0.005 else tr.var()  # samakan satuan dengan Pred_Sigma
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roll.Date, y=roll.Actual_Vol_Proxy, name="Proksi volatilitas aktual",
                             line=dict(color="#64748B", width=1), hovertemplate="%{y:.6f}"))
    fig.add_trace(go.Scatter(x=roll.Date, y=roll.Pred_Sigma, name="Prediksi σ model",
                             line=dict(color=TEAL, width=2), hovertemplate="%{y:.6f}"))
    fig.add_trace(go.Scatter(x=[roll.Date.min(), roll.Date.max()], y=[const, const], name="Variansi konstan",
                             line=dict(color="#E2E8F0", width=1.2, dash="dash"), hovertemplate="%{y:.6f}"))
    st.plotly_chart(style(fig, 440), config={"displaylogo": False})

    def mtable(title, rows):
        body = "".join(f'<tr class="{"best" if best else ""}"><td>{m}</td><td class="mono">{a}</td>'
                       f'<td class="mono">{b}</td><td class="mono">{d}</td></tr>' for m, a, b, d, best in rows)
        return (f'<div class="panel"><h4>{title}</h4><table class="tbl"><tr><th>Metrik</th><th>Model</th>'
                f'<th>Pembanding</th><th>Selisih</th></tr>{body}</table></div>')

    imp = lambda a, b: f"{(a - b) / b:+.2%}".replace(".", ",")
    a, b = st.columns(2)
    a.markdown(H(mtable("Return · pembanding rata-rata latih", [
        ("RMSE", f(RET["rmse"], 8), f(RET["rmse_b"], 8), imp(RET["rmse"], RET["rmse_b"]), True),
        ("MAE", f(RET["mae"], 8), "–", "–", False)])), unsafe_allow_html=True)
    b.markdown(H(mtable("Volatilitas · pembanding variansi konstan", [
        ("RMSE", f(VOL["rmse"], 9), f(VOL["rmse_b"], 9), imp(VOL["rmse"], VOL["rmse_b"]), True),
        ("MAE", f(VOL["mae"], 9), "–", "–", False)])), unsafe_allow_html=True)
    st.caption("Evaluasi 1-step rolling pada 291 data uji. Metrik di atas adalah hasil penelitian final; selisih negatif berarti model lebih akurat.")

# ── Tab 3 ───────────────────────────────────────────────────────────────────
with t3:
    if src["fc"] == "fallback":
        st.info("Data proyeksi belum dimuat: grafik ini ilustratif. Push `tlkm_forecast_10d.csv` hasil model (R/rugarch) ke folder yang sama.")
    L, R = st.columns([1.6, 1])
    hz = st.slider("Horizon (hari bursa)", 1, 10, 1, format="T+%d")
    sel = fc[fc.Horizon == hz].iloc[0]
    sub = fc[fc.Horizon <= hz]
    q, qn = stats.t.ppf(conf, NU) * np.sqrt((NU - 2) / NU), stats.norm.ppf(conf)  # t distandarisasi (var = 1)
    var_day = nominal * (q * sel.Forecast_Sigma - sel.Forecast_Return)
    var_norm = nominal * (qn * sel.Forecast_Sigma - sel.Forecast_Return)
    var_cum = nominal * (q * np.sqrt((sub.Forecast_Sigma ** 2).sum()) - sub.Forecast_Return.sum())

    xl = [f"T+{h}" for h in fc.Horizon]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.65, .35], vertical_spacing=.08,
                        subplot_titles=("Proyeksi σ", "Proyeksi return"))
    fig.add_trace(go.Scatter(x=xl, y=fc.Forecast_Sigma, name="σ proyeksi", mode="lines+markers",
                             line=dict(color=TEAL, width=2.5), hovertemplate="%{y:.5f}"), 1, 1)
    fig.add_trace(go.Scatter(x=[f"T+{hz}"], y=[sel.Forecast_Sigma], name="Horizon dipilih", mode="markers",
                             marker=dict(color=GOLD, size=13, line=dict(color="#0B0F17", width=2)), hovertemplate="%{y:.5f}"), 1, 1)
    fig.add_trace(go.Bar(x=xl, y=fc.Forecast_Return, name="Return proyeksi", marker_color=SLATE,
                         hovertemplate="%{y:.7f}"), 2, 1)
    fig.update_yaxes(tickformat=".4f", row=1, col=1)
    L.plotly_chart(style(fig, 500), config={"displaylogo": False})
    R.markdown(H(f"""
    <div class="panel"><h4>Value-at-Risk · T+{hz} · {conf:.0%}</h4>
    <div class="td mono" style="color:#8A94A7;font-size:.78rem">Kerugian maksimum 1 hari pada T+{hz}</div>
    <div class="bigvar">{rp(var_day)}</div>
    <span class="badge b-coral">{f(var_day / nominal * 100, 2)}% dari nominal</span>
    <table class="tbl" style="margin-top:14px">
    <tr><td>σ T+{hz}</td><td class="mono">{f(sel.Forecast_Sigma, 5)}</td></tr>
    <tr><td>Kuantil Student-t (ν = {f(NU, 2)}, var = 1)</td><td class="mono">{f(q, 4)}</td></tr>
    <tr><td>Kuantil normal</td><td class="mono">{f(qn, 4)}</td></tr>
    <tr><td>VaR bila diasumsikan normal</td><td class="mono">{rp(var_norm)}</td></tr>
    <tr class="best"><td>VaR kumulatif T+1 s.d. T+{hz}</td><td class="mono">{rp(var_cum)}</td></tr></table>
    <p class="note" style="font-size:.78rem;margin-top:10px">VaR = V·(q·σ − μ). Versi kumulatif menjumlahkan variansi harian
    dan mengabaikan autokorelasi return antarhari (aproksimasi). Pada 99%, t-Student memberi VaR lebih besar dari normal
    karena ekor yang tebal.</p></div>"""), unsafe_allow_html=True)

# ── Tab 4 ───────────────────────────────────────────────────────────────────
with t4:
    L, R = st.columns([1.5, 1])
    rows = ""
    for n_, est, p in PARAMS:
        sig = p < .05
        w = min(-np.log10(max(p, 1e-6)), 6) / 6 * 100
        rows += (f'<tr><td class="mono">{n_}</td><td class="mono">{f(est, 6)}</td><td class="mono">{f(p, 6)}</td>'
                 f'<td style="width:34%">{bar([(w, TEAL if sig else "#475569")])}</td>'
                 f'<td><span class="badge b-{"teal" if sig else "mut"}">{stars(p)}</span></td></tr>')
    L.markdown(H(f"""
    <div class="panel"><h4>Estimasi parameter AR(2)–sGARCH(1,1), Student-t</h4>
    <table class="tbl"><tr><th>Parameter</th><th>Estimasi</th><th>p-value</th><th>Kekuatan bukti (−log₁₀ p)</th><th>Sig.</th></tr>{rows}</table>
    <p class="note" style="font-size:.82rem;margin-top:12px">*** p&lt;0,01 · ** p&lt;0,05 · * p&lt;0,1 · ns tidak signifikan.
    ω dan α₁ tidak signifikan secara individual; dinamika volatilitas ditopang β₁ (p &lt; 0,001), dengan
    α₁ + β₁ = {f(PERSIST, 6)}. Ekor tebal terkonfirmasi oleh ν = {f(NU, 4)} (p = 0,000987).</p></div>"""), unsafe_allow_html=True)
    info = "".join(f'<tr class="{"best" if k == "AIC" else ""}"><td>{k}</td><td class="mono">{f(v, d)}</td></tr>' for k, v, d in INFO)
    dg = "".join(trow(n_, f"{s} · {df} · p = {f(p, 4)}", "Lolos", "teal") +
                 bar([(min(p / .05, 1) * 100, TEAL)]) for n_, s, df, p in DIAG)
    R.markdown(H(f"""
    <div class="panel"><h4>Kriteria informasi</h4><table class="tbl">{info}</table>
    <h4 style="margin-top:20px">Diagnostik residual terstandarisasi (lag 10)</h4>{dg}
    <p class="note" style="font-size:.78rem;margin-top:8px">Bar penuh = p-value ≥ 0,05 (tidak ada sisa autokorelasi atau efek ARCH).</p></div>"""),
        unsafe_allow_html=True)
