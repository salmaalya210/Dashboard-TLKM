import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ───────────────────────── Konfigurasi ─────────────────────────
st.set_page_config(page_title="Dashboard Analisis Saham TLKM", layout="wide")

NAVY, BLUE, RED, GOLD = "#0F172A", "#1E3A8A", "#DC2626", "#D97706"
GRID = "#EEF2F7"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp { font-family: 'Inter', sans-serif; }
.stApp { background: #F8FAFC; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #E2E8F0; }

/* Hero */
.hero { background: linear-gradient(120deg, #0F172A 0%, #1E3A8A 100%); border-radius: 18px;
        padding: 1.6rem 2rem; margin-bottom: 1.2rem; display: flex; justify-content: space-between;
        align-items: center; flex-wrap: wrap; gap: 1rem; }
.hero .eyebrow { font-size: .72rem; letter-spacing: .14em; color: #FBBF24; font-weight: 600; }
.hero h1 { color: #fff; font-size: 1.7rem; font-weight: 700; margin: .3rem 0 .2rem; padding: 0; }
.hero p { color: #CBD5E1; margin: 0; font-size: .9rem; }
.chip { display: inline-block; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22);
        color: #fff; padding: .3rem .85rem; border-radius: 999px; font-size: .78rem; margin-left: .4rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid #E2E8F0; }
.stTabs [data-baseweb="tab"] { height: 2.8rem; padding: 0 1.1rem; font-weight: 600; color: #64748B; }
.stTabs [aria-selected="true"] { color: #1E3A8A; }
.stTabs [data-baseweb="tab-highlight"] { background: #D97706; height: 3px; }

/* Section title */
.sec { margin: 1.8rem 0 .8rem; }
.sec h3 { font-size: 1.08rem; font-weight: 700; color: #0F172A; margin: 0; padding: 0; }
.sec span { font-size: .84rem; color: #64748B; }

/* Cards */
.card { background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 1rem 1.2rem;
        box-shadow: 0 1px 2px rgba(15,23,42,.04); height: 100%; }
.kpi { border-top: 3px solid var(--accent, #1E3A8A); }
.kpi .label { font-size: .72rem; color: #64748B; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
.kpi .value { font-size: 1.6rem; font-weight: 700; color: #0F172A; margin: .35rem 0 .25rem; line-height: 1.15; }
.kpi .sub { font-size: .8rem; color: #64748B; }

/* Step */
.step .head { display: flex; align-items: center; gap: .6rem; margin-bottom: .6rem; }
.step .num { background: #1E3A8A; color: #fff; width: 1.6rem; height: 1.6rem; border-radius: 50%;
             display: inline-flex; align-items: center; justify-content: center; font-size: .78rem; font-weight: 700; }
.step .title { font-weight: 600; color: #0F172A; font-size: .95rem; }
.badge { display: inline-block; font-size: .72rem; font-weight: 600; padding: .15rem .6rem; border-radius: 999px;
         background: #ECFDF5; color: #047857; margin-bottom: .55rem; }
.step p { margin: .15rem 0; font-size: .84rem; color: #475569; line-height: 1.5; }

/* Tabel */
.tbl table { width: 100%; border-collapse: collapse; font-size: .87rem; }
.tbl th { text-align: right; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;
          color: #64748B; font-weight: 600; padding: .5rem .8rem; border-bottom: 1px solid #E2E8F0; }
.tbl td { text-align: right; padding: .5rem .8rem; color: #334155; border-bottom: 1px solid #F1F5F9;
          font-variant-numeric: tabular-nums; }
.tbl th:first-child, .tbl td:first-child { text-align: left; font-weight: 600; color: #0F172A; }
.tbl tr:last-child td { border-bottom: none; }
.tbl tr.hl td { background: #FFFBEB; }
.tbl tr.hl td:first-child { box-shadow: inset 3px 0 0 #D97706; }

/* Chart */
div[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #E2E8F0; border-radius: 14px;
                                   padding: .3rem; overflow: hidden; }

/* Insight */
.insight { background: #fff; border: 1px solid #E2E8F0; border-left: 5px solid #D97706;
           border-radius: 14px; padding: 1.1rem 1.4rem; color: #334155; }
.insight h4 { margin: 0 0 .5rem; color: #0F172A; font-size: 1rem; }
.insight ul { margin: 0; padding-left: 1.1rem; line-height: 1.75; font-size: .9rem; }
.insight .note { margin-top: .8rem; padding-top: .7rem; border-top: 1px dashed #E2E8F0;
                 font-size: .8rem; color: #64748B; line-height: 1.6; }
.side-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: .8rem 1rem;
             font-size: .85rem; color: #334155; line-height: 1.8; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ───────────────────────── Helper ─────────────────────────
def idn(x: float, d: int = 2) -> str:
    """Format angka ala Indonesia (titik ribuan, koma desimal)."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def dec(x: float, d: int) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="sec"><h3>{title}</h3><span>{sub}</span></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str, accent: str = BLUE) -> str:
    return (f'<div class="card kpi" style="--accent:{accent}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def step(n: int, title: str, verdict: str, lines: list[str]) -> str:
    body = "".join(f"<p>{l}</p>" for l in lines)
    return (f'<div class="card step"><div class="head"><span class="num">{n}</span>'
            f'<span class="title">{title}</span></div><div class="badge">{verdict}</div>{body}</div>')


def html_table(df: pd.DataFrame, fmt: dict, hl: int | None = None) -> str:
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for i, r in df.iterrows():
        cells = "".join(f"<td>{fmt[c](r[c]) if c in fmt else r[c]}</td>" for c in df.columns)
        rows += f'<tr class="{"hl" if i == hl else ""}">{cells}</tr>'
    return f'<div class="card tbl"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def base_fig(title: str, h: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="simple_white", height=h, margin=dict(l=12, r=12, t=48, b=12),
        title=dict(text=title, x=0.02, font=dict(size=14, color=NAVY)),
        paper_bgcolor="#fff", plot_bgcolor="#fff", showlegend=False, hovermode="x unified",
        font=dict(family="Inter, sans-serif", color="#334155", size=12),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


@st.cache_data
def load_data(path: str = "TLKM.xlsx") -> pd.DataFrame:
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    df["Return"] = df["Close"].pct_change()
    return df


# ───────────────────────── Data ─────────────────────────
try:
    data = load_data()
except FileNotFoundError:
    st.error("File `TLKM.xlsx` tidak ditemukan. Letakkan di folder yang sama dengan `app.py`.")
    st.stop()

dmin, dmax = data["Date"].min().date(), data["Date"].max().date()
n_obs = f"{len(data):,}".replace(",", ".")

# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.markdown("### TLKM")
    st.caption("Final Project · Analisis Runtun Waktu")
    st.markdown("**Filter periode**")
    PRESET = {"Semua data": None, "1 tahun terakhir": 12, "6 bulan terakhir": 6, "3 bulan terakhir": 3}
    pilihan = st.selectbox("Periode", [*PRESET, "Kustom"], index=0, label_visibility="collapsed")
    if pilihan == "Kustom":
        rentang = st.date_input("Rentang tanggal", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                                label_visibility="collapsed")
    elif PRESET[pilihan] is None:
        rentang = (dmin, dmax)
    else:
        rentang = ((pd.Timestamp(dmax) - pd.DateOffset(months=PRESET[pilihan])).date(), dmax)
    st.caption("Berlaku untuk tab Analisis Deskriptif.")
    obs_slot = st.empty()
    st.markdown("**Model terpilih**")
    st.markdown(
        '<div class="side-card"><b>ARMA(2,4) – sGARCH(1,2)</b><br>'
        'RMSE <b>0,02077211</b><br>MAE <b>0,01459418</b></div>',
        unsafe_allow_html=True,
    )

if isinstance(rentang, (tuple, list)):
    start, end = (rentang[0], rentang[-1])
else:
    start = end = rentang
df = data[(data["Date"].dt.date >= start) & (data["Date"].dt.date <= end)]
obs_slot.markdown(
    f'<div class="side-card">Jumlah pengamatan<br><b style="font-size:1.25rem;color:#1E3A8A">'
    f'{len(df):,}'.replace(",", ".") + f'</b> dari {n_obs}<br>'
    f'<span style="color:#64748B;font-size:.78rem">{start:%d/%m/%Y} – {end:%d/%m/%Y}</span></div>',
    unsafe_allow_html=True,
)

# ───────────────────────── Hero ─────────────────────────
st.markdown(
    f"""
    <div class="hero">
      <div>
        <div class="eyebrow">FINAL PROJECT · ANALISIS RUNTUN WAKTU</div>
        <h1>PT Telkom Indonesia Tbk (TLKM)</h1>
        <p>Analisis deskriptif harga saham dan pemodelan volatilitas ARMA–GARCH</p>
      </div>
      <div>
        <span class="chip">{dmin:%d/%m/%Y} – {dmax:%d/%m/%Y}</span>
        <span class="chip">{n_obs} observasi</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Analisis Deskriptif", "Runtun Waktu & Peramalan"])

# ───────────────────────── TAB 1 ─────────────────────────
with tab1:
    ret = df["Return"].dropna()
    if df.empty or ret.empty:
        st.warning("Data pada rentang tanggal terpilih tidak cukup. Perluas rentang tanggal.")
    else:
        c = df["Close"]
        section("Ringkasan Statistik", f"Periode {start:%d/%m/%Y} – {end:%d/%m/%Y}")
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Rata-rata Harga Penutupan", idn(c.mean()),
                        f"Median {idn(c.median())} · Std {idn(c.std())}", BLUE), unsafe_allow_html=True)
        k2.markdown(kpi("Rentang Harga Penutupan", f"{idn(c.min(), 0)} – {idn(c.max(), 0)}",
                        f"Q1 {idn(c.quantile(.25))} · Q3 {idn(c.quantile(.75))}", NAVY), unsafe_allow_html=True)
        k3.markdown(kpi("Rata-rata Return Harian", f"{idn(ret.mean() * 100, 4)}%",
                        f"Volatilitas harian (Std) {idn(ret.std() * 100, 3)}%", GOLD), unsafe_allow_html=True)
        k4.markdown(kpi("Rentang Return Harian", f"{idn(ret.min() * 100, 2)}% – {idn(ret.max() * 100, 2)}%",
                        f"{len(df):,} observasi terpilih".replace(",", "."), RED), unsafe_allow_html=True)

        section("Pergerakan Harga & Return", "Return berfluktuasi di sekitar nol dengan periode volatil yang mengelompok")
        g1, g2 = st.columns(2)

        fig = base_fig("Harga Penutupan (Rp)")
        fig.add_trace(go.Scatter(x=df["Date"], y=c, line=dict(color=BLUE, width=1.8), fill="tozeroy",
                                 fillcolor="rgba(30,58,138,.08)", hovertemplate="Rp %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(range=[c.min() * 0.95, c.max() * 1.03])
        with g1:
            show(fig)

        fig = base_fig("Return Harian")
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Return"], line=dict(color=NAVY, width=1),
                                 hovertemplate="%{y:.2%}<extra></extra>"))
        fig.add_hline(y=0, line_dash="dot", line_color=RED, line_width=1.2)
        fig.update_yaxes(tickformat=".0%")
        with g2:
            show(fig)

        if "Volume" in df.columns:
            section("Volume Perdagangan")
            fig = base_fig("Volume Harian", 280)
            fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], marker_color=GOLD, opacity=0.85,
                                 hovertemplate="%{y:,.0f}<extra></extra>"))
            show(fig)

        with st.expander("Lihat cuplikan data (100 baris terakhir)"):
            st.dataframe(df.tail(100).sort_values("Date", ascending=False),
                         width="stretch", hide_index=True)

# ───────────────────────── TAB 2 (hasil final R) ─────────────────────────
with tab2:
    section("Ringkasan Model", "Hasil final pemodelan di R")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi("Uji ADF Return", "p = 0,01", "Dickey-Fuller −12,177 · stasioner", BLUE), unsafe_allow_html=True)
    m2.markdown(kpi("Model Mean", "ARMA(2,4)", "AIC −7.114,39", NAVY), unsafe_allow_html=True)
    m3.markdown(kpi("Model Varians", "sGARCH(1,2)", "AIC −5,0237", GOLD), unsafe_allow_html=True)
    m4.markdown(kpi("Akurasi (in-sample)", "RMSE 0,0208", "MAE 0,0146", RED), unsafe_allow_html=True)

    section("Tahapan Analisis", "Empat langkah validasi sebelum model dipakai meramal")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(step(1, "Stasioneritas", "Return stasioner", [
        "Harga awal: p = 0,5502 (belum stasioner).",
        "Return: p = 0,01 (stasioner).",
    ]), unsafe_allow_html=True)
    s2.markdown(step(2, "Efek ARCH", "Efek ARCH terdeteksi", [
        "ARCH-LM signifikan pada lag 1 s.d. 20.",
        "Lag 1: p = 9,99e-19; lag 20: p = 1,96e-26.",
    ]), unsafe_allow_html=True)
    s3.markdown(step(3, "Estimasi sGARCH(1,2)", "α, β1, β2 signifikan", [
        "α1 = 0,022563 · β1 = 0,541634 · β2 = 0,434803 (p = 0,0000).",
        "ω tidak signifikan (p = 0,2067). Persistensi 0,9990.",
        "Log-Likelihood = 3.655,71.",
    ]), unsafe_allow_html=True)
    s4.markdown(step(4, "Diagnostik Residual", "Lolos uji utama", [
        "Weighted Ljung-Box p &gt; 0,05 (bebas autokorelasi).",
        "Weighted ARCH-LM lag 4, 6, 8: p = 0,3200; 0,7045; 0,8327.",
    ]), unsafe_allow_html=True)

    section("Pemilihan Model Varians", "Nilai terkecil = terbaik; sGARCH(1,2) unggul pada AIC")
    ic = pd.DataFrame({
        "Model": ["sGARCH(1,0)", "sGARCH(1,1)", "sGARCH(1,2)", "sGARCH(2,2)"],
        "AIC": [0.5691124, -5.022952, -5.023721, -5.022343],
        "BIC": [0.6018622, -4.986563, -4.983694, -4.978676],
        "Shibata": [0.5690361, -5.023046, -5.023835, -5.022478],
        "Hannan-Quinn": [0.5813332, -5.009373, -5.008785, -5.006048],
    })
    f4 = lambda v: dec(v, 4)
    st.markdown(html_table(ic, {k: f4 for k in ic.columns[1:]}, hl=int(ic["AIC"].idxmin())),
                unsafe_allow_html=True)

    section("Peramalan 10 Hari Bursa ke Depan",
            f"T0 = data terakhir ({dmax:%d/%m/%Y}) · T+1 = hari bursa pertama setelahnya, T+10 = hari bursa ke-10")
    fc = pd.DataFrame({
        "Periode": [f"T+{i}" for i in range(1, 11)],
        "Return": [0.002700, -0.001377, 0.0004222, -0.0008668, -0.0008094,
                   -0.0001268, 0.0003229, 0.0002979, 0.00005627, -0.0001006],
        "Sigma": [0.03165, 0.03171, 0.03168, 0.03169, 0.03168,
                  0.03168, 0.03168, 0.03168, 0.03168, 0.03167],
    })
    f1, f2 = st.columns(2)
    fig = base_fig("Peramalan Return (T+1 s.d. T+10)")
    fig.add_trace(go.Bar(x=fc["Periode"], y=fc["Return"],
                         marker_color=[BLUE if v >= 0 else RED for v in fc["Return"]],
                         hovertemplate="%{y:.4%}<extra></extra>"))
    fig.update_yaxes(tickformat=".2%")
    with f1:
        show(fig)

    fig = base_fig("Peramalan Sigma / Simpangan Baku (T+1 s.d. T+10)")
    fig.add_trace(go.Scatter(x=fc["Periode"], y=fc["Sigma"] * 100, mode="lines+markers",
                             line=dict(color=GOLD, width=2.5), marker=dict(size=7),
                             hovertemplate="%{y:.3f}%<extra></extra>"))
    fig.update_yaxes(range=[3.10, 3.24], ticksuffix="%")
    with f2:
        show(fig)
    st.caption("Sumbu Y sigma dipersempit agar variasi kecilnya terlihat; secara nilai, sigma praktis datar.")

    st.markdown(html_table(fc, {"Return": lambda v: dec(v, 7), "Sigma": lambda v: dec(v, 5)}),
                unsafe_allow_html=True)

    section("Kesimpulan & Rekomendasi")
    st.markdown(
        """
        <div class="insight">
          <h4>Insight</h4>
          <ul>
            <li>Ramalan return berfluktuasi tipis di sekitar nol, sehingga tidak ada arah pergerakan yang dominan.</li>
            <li>Volatilitas harian stabil di sekitar 3,17%, lebih tinggi dari simpangan baku return sampel (2,10%)
                yang menandakan kondisi volatilitas terkini relatif tinggi.</li>
            <li>Uji Sign Bias signifikan (Negative Sign Bias p = 1,545e-7), sehingga model asimetris
                <b>TARCH/EGARCH</b> layak dicoba.</li>
          </ul>
          <div class="note"><b>Keterbatasan:</b> Weighted Ljung-Box pada residual kuadrat masih signifikan,
          uji Nyblom menunjukkan ketidakstabilan parameter (ω), dan uji Adjusted Pearson menolak asumsi normal,
          sehingga distribusi inovasi std/ged patut dipertimbangkan. RMSE dan MAE dihitung in-sample
          (nilai fitted vs aktual).</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
