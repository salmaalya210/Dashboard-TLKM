import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ───────────────────────── Konfigurasi ─────────────────────────
st.set_page_config(page_title="Dashboard Analisis Saham TLKM", layout="wide")

NAVY, BLUE, RED, GOLD = "#0F172A", "#1E3A8A", "#DC2626", "#D97706"

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #F8FAFC; }}
    .block-container {{ padding-top: 2rem; max-width: 1400px; }}
    h1, h2, h3 {{ color: {NAVY}; }}
    .card {{
        background: #fff; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 1rem 1.2rem; box-shadow: 0 1px 3px rgba(15,23,42,.05);
        height: 100%; margin-bottom: .6rem;
    }}
    .kpi-label {{ font-size: .78rem; color: #64748B; text-transform: uppercase; letter-spacing: .04em; }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 700; color: {BLUE}; margin: .2rem 0; }}
    .kpi-sub {{ font-size: .8rem; color: #475569; line-height: 1.5; }}
    .card h4 {{ color: {NAVY}; margin: 0 0 .5rem 0; font-size: 1rem; }}
    .card ul {{ margin: 0; padding-left: 1.1rem; color: #334155; font-size: .88rem; line-height: 1.7; }}
    .insight {{
        background: #fff; border: 1px solid #E2E8F0; border-left: 5px solid {GOLD};
        border-radius: 14px; padding: 1rem 1.3rem; color: #334155;
    }}
    section[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid #E2E8F0; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ───────────────────────── Helper ─────────────────────────
def idn(x: float, d: int = 2) -> str:
    """Format angka ala Indonesia (titik ribuan, koma desimal)."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def kpi(label: str, value: str, sub: str) -> str:
    return (
        f'<div class="card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


def card(title: str, items: list[str]) -> str:
    lis = "".join(f"<li>{i}</li>" for i in items)
    return f'<div class="card"><h4>{title}</h4><ul>{lis}</ul></div>'


def style_fig(fig: go.Figure, title: str, h: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY)),
        template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="#fff", plot_bgcolor="#fff", hovermode="x unified",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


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

# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.markdown("### 📈 TLKM Dashboard")
    st.caption("Final Project Analisis Runtun Waktu")
    rentang = st.date_input("Rentang tanggal (Tab 1)", value=(dmin, dmax),
                            min_value=dmin, max_value=dmax)
    st.divider()
    st.markdown("**Model Terpilih**")
    st.markdown(
        "`ARMA(2,4)–sGARCH(1,2)`  \n"
        "RMSE = **0,02077211**  \n"
        "MAE = **0,01459418**"
    )

if isinstance(rentang, (tuple, list)) and len(rentang) == 2:
    start, end = rentang
else:
    start = end = rentang[0] if isinstance(rentang, (tuple, list)) else rentang

df = data[(data["Date"].dt.date >= start) & (data["Date"].dt.date <= end)]

# ───────────────────────── Header ─────────────────────────
st.title("Dashboard Analisis Saham PT Telkom Indonesia Tbk (TLKM)")
st.caption(f"Data historis {data['Date'].min():%d/%m/%Y} – {data['Date'].max():%d/%m/%Y} "
           f"({len(data):,} observasi)".replace(",", "."))

tab1, tab2 = st.tabs(["Analisis Deskriptif", "Analisis Runtun Waktu & Peramalan (ARMA-GARCH)"])

# ───────────────────────── TAB 1 ─────────────────────────
with tab1:
    ret = df["Return"].dropna()
    if df.empty or ret.empty:
        st.warning("Data pada rentang tanggal terpilih tidak cukup. Perluas rentang tanggal.")
    else:
        c = df["Close"]
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Rata-rata Harga Penutupan", idn(c.mean()),
                        f"Median: {idn(c.median())}<br>Std. Deviasi: {idn(c.std())}"),
                    unsafe_allow_html=True)
        k2.markdown(kpi("Rentang Harga Penutupan", f"{idn(c.min(), 0)} – {idn(c.max(), 0)}",
                        f"Q1: {idn(c.quantile(.25))}<br>Q3: {idn(c.quantile(.75))}"),
                    unsafe_allow_html=True)
        k3.markdown(kpi("Rata-rata Return Harian", f"{idn(ret.mean() * 100, 4)}%",
                        f"Volatilitas harian (Std): {idn(ret.std() * 100, 3)}%"),
                    unsafe_allow_html=True)
        k4.markdown(kpi("Rentang Return Harian",
                        f"{idn(ret.min() * 100, 2)}% – {idn(ret.max() * 100, 2)}%",
                        f"Jumlah observasi terpilih: {len(df):,}".replace(",", ".")),
                    unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        fig = px.line(df, x="Date", y="Close", color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title=None, yaxis_title="Harga (Rp)")
        g1.plotly_chart(style_fig(fig, "Harga Penutupan (Close)"), use_container_width=True)

        fig = px.line(df.dropna(subset=["Return"]), x="Date", y="Return",
                      color_discrete_sequence=[NAVY])
        fig.add_hline(y=0, line_dash="dash", line_color=RED, line_width=1.2)
        fig.update_layout(xaxis_title=None, yaxis_title="Return", yaxis_tickformat=".1%")
        g2.plotly_chart(style_fig(fig, "Return Harian (Volatility Clustering)"),
                        use_container_width=True)

        if "Volume" in df.columns:
            fig = px.bar(df, x="Date", y="Volume", color_discrete_sequence=[GOLD])
            fig.update_layout(xaxis_title=None, yaxis_title="Volume")
            st.plotly_chart(style_fig(fig, "Volume Perdagangan", 320), use_container_width=True)

        with st.expander("Cuplikan data"):
            st.dataframe(df.tail(100).sort_values("Date", ascending=False),
                         use_container_width=True, hide_index=True)

# ───────────────────────── TAB 2 (hasil final R) ─────────────────────────
with tab2:
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi("Uji ADF Return", "p = 0,01", "Dickey-Fuller = −12,177<br>Stasioner"),
                unsafe_allow_html=True)
    m2.markdown(kpi("Model Mean", "ARMA(2,4)", "AIC = −7.114,39"), unsafe_allow_html=True)
    m3.markdown(kpi("Model Varians", "sGARCH(1,2)", "AIC = −5,0237"), unsafe_allow_html=True)
    m4.markdown(kpi("Akurasi", "RMSE 0,0208", "MAE = 0,0146"), unsafe_allow_html=True)

    st.markdown("#### Tahapan & Validasi Diagnostik")
    d1, d2 = st.columns(2)
    d1.markdown(card("1. Uji Stasioneritas (ADF)", [
        "Harga awal belum stasioner (p = 0,5502).",
        "Return sudah stasioner (p = 0,01).",
    ]), unsafe_allow_html=True)
    d2.markdown(card("2. Uji Efek ARCH (ARCH-LM)", [
        "Signifikan pada lag 1 s.d. 20 (p &lt; 0,05 di semua lag).",
        "Lag 1: p = 9,99e-19; lag 20: p = 1,96e-26.",
        "Mengindikasikan heteroskedastisitas → layak GARCH.",
    ]), unsafe_allow_html=True)
    d3, d4 = st.columns(2)
    d3.markdown(card("3. Estimasi Parameter sGARCH(1,2)", [
        "alpha1 = 0,022563; beta1 = 0,541634; beta2 = 0,434803 (p = 0,0000).",
        "omega ≈ 0,000001 tidak signifikan (p = 0,2067).",
        "Persistensi α + β = 0,9990; Log-Likelihood = 3.655,71.",
    ]), unsafe_allow_html=True)
    d4.markdown(card("4. Diagnostik Residual", [
        "Bebas autokorelasi (Weighted Ljung-Box p > 0,05).",
        "Efek ARCH tertangani (Weighted ARCH-LM lag 4, 6, 8: "
        "p = 0,3200; 0,7045; 0,8327).",
    ]), unsafe_allow_html=True)

    st.markdown("#### Perbandingan Kriteria Informasi")
    ic = pd.DataFrame({
        "Model": ["sGARCH(1,0)", "sGARCH(1,1)", "sGARCH(1,2)", "sGARCH(2,2)"],
        "AIC": [0.5691124, -5.022952, -5.023721, -5.022343],
        "BIC": [0.6018622, -4.986563, -4.983694, -4.978676],
        "Shibata": [0.5690361, -5.023046, -5.023835, -5.022478],
        "Hannan-Quinn": [0.5813332, -5.009373, -5.008785, -5.006048],
    })
    best = ic["AIC"].idxmin()
    styled = (ic.style.format(decimal=",", precision=4, subset=ic.columns[1:])
              .apply(lambda r: [f"background-color:#FEF3C7;font-weight:600" if r.name == best else ""] * len(r),
                     axis=1))
    st.dataframe(styled, use_container_width=True, hide_index=True)
    st.caption("Baris yang disorot = model terbaik berdasarkan AIC terkecil.")

    st.markdown("#### Peramalan 10 Periode ke Depan")
    fc = pd.DataFrame({
        "Periode": [f"T+{i}" for i in range(1, 11)],
        "Return": [0.002700, -0.001377, 0.0004222, -0.0008668, -0.0008094,
                   -0.0001268, 0.0003229, 0.0002979, 0.00005627, -0.0001006],
        "Sigma": [0.03165, 0.03171, 0.03168, 0.03169, 0.03168,
                  0.03168, 0.03168, 0.03168, 0.03168, 0.03167],
    })
    f1, f2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=fc["Periode"], y=fc["Return"], mode="lines+markers",
                               line=dict(color=BLUE, width=2.5), name="Return"))
    fig.add_hline(y=0, line_dash="dash", line_color=RED, line_width=1.2)
    fig.update_layout(yaxis_title="Return", yaxis_tickformat=".2%")
    f1.plotly_chart(style_fig(fig, "Ramalan Return (Series)"), use_container_width=True)

    fig = go.Figure(go.Scatter(x=fc["Periode"], y=fc["Sigma"] * 100, mode="lines+markers",
                               line=dict(color=GOLD, width=2.5), name="Sigma (%)"))
    fig.update_layout(yaxis_title="Sigma (%)", yaxis_range=[3.10, 3.24])
    f2.plotly_chart(style_fig(fig, "Ramalan Volatilitas (Sigma %)"), use_container_width=True)

    st.dataframe(
        fc.style.format({"Return": "{:.7f}", "Sigma": "{:.5f}"}, decimal=","),
        use_container_width=True, hide_index=True,
    )

    st.markdown(
        """
        <div class="insight">
        <b>Insight & Rekomendasi</b>
        <ul style="margin:.5rem 0 0 0; padding-left:1.1rem; line-height:1.7;">
        <li>Ramalan return berfluktuasi tipis di sekitar nol → tidak ada arah pergerakan harga yang dominan.</li>
        <li>Volatilitas harian stabil di kisaran ±3,17% sepanjang horizon 10 periode,
        lebih tinggi dari simpangan baku return sampel (2,10%) → kondisi volatilitas terkini relatif tinggi.</li>
        <li>Uji Sign Bias signifikan (p = 1,545e-7) → terdapat efek asimetri; pertimbangkan
        pengembangan ke model asimetris seperti <b>TARCH/EGARCH</b>.</li>
        <li><b>Keterbatasan:</b> Weighted Ljung-Box residual kuadrat masih signifikan, uji Nyblom
        menunjukkan ketidakstabilan parameter (omega), dan uji Adjusted Pearson menolak asumsi normal →
        pertimbangkan distribusi inovasi std/ged. RMSE &amp; MAE dihitung in-sample (fitted vs aktual).</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
