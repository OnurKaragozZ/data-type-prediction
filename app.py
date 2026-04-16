"""
Streamlit Arayüzü
------------------
Veri Tipi Tahmin Sistemi için profesyonel Streamlit uygulaması.
Drag & drop dosya yükleme, görsel tahmin sonuçları, indirme desteği.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import io
import time

from ml_model import HybridTahminSistemi, ETIKET_RENKLERI
from config import (
    SINIF_BASI_MIN, SINIF_BASI_MAX, SINIF_BASI_VARSAYILAN, SINIF_BASI_ADIM,
    NULL_UYARI_ESIGI, UYGULAMA_ADI, UYGULAMA_IKONU,
    DESTEKLENEN_FORMATLAR, MAKS_DOSYA_BOYUTU_MB,
    VARSAYILAN_CIKTI_EXCEL, VARSAYILAN_CIKTI_CSV,
)

# ── SAYFA AYARLARI ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=UYGULAMA_ADI,
    page_icon=UYGULAMA_IKONU,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── ÖZEL CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── TEMEL TİPOGRAFİ ─────────────────────────────────────────── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── ANA ARKA PLAN ───────────────────────────────────────────── */
    .stApp {
        background: linear-gradient(150deg, #f8f6ff 0%, #f0eeff 40%, #fdf4fb 100%);
    }

    /* ── SIDEBAR ─────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ede9fe 0%, #f5f3ff 100%);
        border-right: 1px solid rgba(139, 92, 246, 0.15);
        box-shadow: 2px 0 16px rgba(109, 40, 217, 0.06);
    }

    /* Sidebar tüm yazılar */
    [data-testid="stSidebar"] * {
        color: #3b2f6b !important;
    }

    /* Sidebar bölüm başlıkları */
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: #6d28d9 !important;
        font-weight: 700 !important;
        letter-spacing: 0.02em;
    }

    /* Sidebar widget etiketleri */
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stRadio > label,
    [data-testid="stSidebar"] .stSelectbox > label,
    [data-testid="stSidebar"] .stSlider > label {
        color: #5b21b6 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }

    /* Sidebar radio seçenekleri */
    [data-testid="stSidebar"] .stRadio label span {
        color: #3b2f6b !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        text-transform: none !important;
    }

    /* Sidebar slider değer etiketi */
    [data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {
        color: #7c3aed !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }

    /* Sidebar slider min/max */
    [data-testid="stSidebar"] [data-testid="stSlider"] p {
        color: #7c6fb0 !important;
    }

    /* ── SIDEBAR DIVIDER ─────────────────────────────────────────── */
    [data-testid="stSidebar"] hr {
        border-top: 1px solid rgba(139, 92, 246, 0.2) !important;
        margin: 1rem 0 !important;
    }

    /* ── METRİK KARTLARI ─────────────────────────────────────────── */
    [data-testid="stMetricValue"] {
        font-size: 1.9rem !important;
        font-weight: 800 !important;
        color: #6d28d9 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #6b7280 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricDelta"] {
        color: #059669 !important;
        font-weight: 600 !important;
    }

    /* ── HERO BAŞLIK ─────────────────────────────────────────────── */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 45%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }
    .hero-sub {
        text-align: center;
        color: #6b7280;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }

    /* ── ANA İÇERİK BAŞLIKLARI ───────────────────────────────────── */
    h2, h3 {
        color: #1e1b4b !important;
        font-weight: 700 !important;
    }
    h4 {
        color: #5b21b6 !important;
        font-weight: 600 !important;
        margin-top: 1.2rem !important;
    }

    /* Markdown başlıkları */
    .stMarkdown h4 {
        color: #6d28d9 !important;
        border-bottom: 1px solid rgba(109,40,217,0.15);
        padding-bottom: 0.4rem;
    }

    /* ── GENEL METİN ─────────────────────────────────────────────── */
    p, span, div {
        color: #374151;
    }

    /* ── TAB BAŞLIKLARI ──────────────────────────────────────────── */
    [data-testid="stTabs"] button {
        color: #7c6fb0 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #6d28d9 !important;
        border-bottom-color: #7c3aed !important;
    }

    /* ── DATAFRAME / TABLO ───────────────────────────────────────── */
    [data-testid="stDataFrame"] * {
        color: #1e1b4b !important;
    }

    /* ── BUTON ───────────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #a855f7);
        color: #ffffff !important;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.5rem;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
        transition: all 0.25s ease;
        width: 100%;
        box-shadow: 0 2px 12px rgba(124, 58, 237, 0.25);
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #6d28d9, #9333ea);
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(109, 40, 217, 0.35);
    }

    /* ── İNDİRME BUTONU ──────────────────────────────────────────── */
    .stDownloadButton > button {
        background: rgba(109,40,217,0.07) !important;
        color: #6d28d9 !important;
        border: 1.5px solid rgba(109,40,217,0.3) !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    .stDownloadButton > button:hover {
        background: rgba(109,40,217,0.15) !important;
        border-color: #7c3aed !important;
        color: #5b21b6 !important;
    }

    /* ── SELECT BOX ──────────────────────────────────────────────── */
    .stSelectbox > div > div {
        background: #ffffff !important;
        border: 1.5px solid rgba(109,40,217,0.25) !important;
        border-radius: 8px !important;
        color: #1e1b4b !important;
    }

    /* ── SUCCESS / WARNING / ERROR MESAJLARI ─────────────────────── */
    [data-testid="stAlert"] {
        border-radius: 10px !important;
    }

    /* ── DIVIDER ─────────────────────────────────────────────────── */
    hr {
        border: none;
        border-top: 1px solid rgba(109, 40, 217, 0.15);
        margin: 1.5rem 0;
    }

    /* ── BİLGİ KUTUSU ────────────────────────────────────────────── */
    .info-box {
        background: rgba(109, 40, 217, 0.06);
        border: 1.5px solid rgba(109, 40, 217, 0.2);
        border-radius: 12px;
        padding: 0.85rem 1.25rem;
        margin: 0.75rem 0;
        color: #4c1d95 !important;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    /* ── TİP BADGE ───────────────────────────────────────────────── */
    .tip-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 2px;
    }

    /* ── INLINE CODE (FORMATLAR VS) ──────────────────────────────── */
    code {
        color: #6d28d9 !important;
        background: rgba(109,40,217,0.1) !important;
        padding: 0.25rem 0.6rem !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }

    /* ── DOSYA YÜKLEYİCİ ─────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: rgba(109,40,217,0.03) !important;
        border: 2px dashed rgba(109,40,217,0.3) !important;
        border-radius: 14px !important;
    }
    
    /* Yükleyici içindeki karanlık alanları kaldırmak için (light modda da iyi dursun) */
    [data-testid="stFileUploaderDropzone"] {
        background: transparent !important;
    }
    
    [data-testid="stFileUploader"] * {
        color: #6d28d9 !important;
    }
    
    /* ── HEADER (ÜST BAR) ────────────────────────────────────────── */
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* ── GİZLE ───────────────────────────────────────────────────── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {visibility: hidden;}

    /* ── SPİNER / PROGRESS ───────────────────────────────────────── */
    .stSpinner > div {
        border-top-color: #7c3aed !important;
    }

</style>
""", unsafe_allow_html=True)



# ── SESSION STATE ─────────────────────────────────────────────────────────────
def init_session():
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'model_egitildi' not in st.session_state:
        st.session_state.model_egitildi = False
    if 'cv_sonuclari' not in st.session_state:
        st.session_state.cv_sonuclari = {}
    if 'sonuc_df' not in st.session_state:
        st.session_state.sonuc_df = None
    if 'yuklu_df' not in st.session_state:
        st.session_state.yuklu_df = None

init_session()


# ── YARDIMCI FONKSİYONLAR ────────────────────────────────────────────────────
def renk_getir(tip: str) -> str:
    return ETIKET_RENKLERI.get(tip, '#94a3b8')


def tip_badge_html(tip: str) -> str:
    renk = renk_getir(tip)
    return (f'<span class="tip-badge" '
            f'style="background:{renk}22; border:1px solid {renk}; color:{renk}">'
            f'{tip}</span>')


def confidence_bar_html(pct: float, renk: str = '#818cf8') -> str:
    return f"""
    <div class="conf-bar-container">
        <div class="conf-bar-fill" style="width:{pct}%; background:{renk};"></div>
    </div>
    """


def dosya_oku(yuklenen_dosya) -> pd.DataFrame:
    isim = yuklenen_dosya.name
    if isim.endswith('.csv'):
        try:
            return pd.read_csv(yuklenen_dosya, encoding='utf-8')
        except UnicodeDecodeError:
            return pd.read_csv(yuklenen_dosya, encoding='latin-1')
    else:
        return pd.read_excel(yuklenen_dosya)


def excel_indir(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Tahmin Sonuçları')
    return buffer.getvalue()


def csv_indir(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')


# ── SİDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Ayarlar")
    st.markdown("---")

    # Tahmin modu
    mod = st.radio(
        "🧠 Tahmin Modu",
        options=['hybrid', 'kural', 'ml'],
        format_func=lambda x: {
            'hybrid': '🔀 Hibrit (Kural + ML)',
            'kural':  '📏 Sadece Kural Tabanlı',
            'ml':     '🤖 Sadece Makine Öğrenmesi',
        }[x],
        index=0,
    )

    st.markdown("---")

    # ML model seçimi
    ml_model_sec = st.selectbox(
        "🌲 ML Algoritması",
        options=['rf', 'gb', 'ens', 'dt'],
        format_func=lambda x: {
            'rf':  'Random Forest 🌲',
            'gb':  'Gradient Boosting 🚀',
            'ens': 'Voting Ensemble 🗳️',
            'dt':  'Decision Tree 🌿',
        }[x],
        disabled=(mod == 'kural'),
    )

    st.markdown("---")

    # Model eğitimi
    st.markdown("### 🏋️ Model Eğitimi")

    n_sample = st.slider(
        "Sınıf Başı Örnek Sayısı",
        min_value=SINIF_BASI_MIN,
        max_value=SINIF_BASI_MAX,
        value=SINIF_BASI_VARSAYILAN,
        step=SINIF_BASI_ADIM,
        help="Sentetik eğitim verisi büyüklüğü. Fazla örnek = daha iyi model ama daha uzun süre."
    )

    if st.button("🚀 Modeli Eğit", use_container_width=True):
        with st.spinner("Model eğitiliyor..."):
            model = HybridTahminSistemi()
            cv = model.egit(n_per_class=n_sample)
            st.session_state.model = model
            st.session_state.model_egitildi = True
            st.session_state.cv_sonuclari = cv
        st.success("✅ Model başarıyla eğitildi!")

    if st.session_state.model_egitildi:
        st.markdown('<div class="info-box">🟢 Model hazır</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="info-box">⚠️ Model henüz eğitilmedi.<br>'
            'Kural tabanlı veya Hibrit modda ML olmadan çalışır.</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("#### 📌 Desteklenen Formatlar")
    st.markdown("`.csv` `.xlsx` `.xls`")
    st.markdown("#### 📌 Desteklenen Tipler")
    for tip, renk in ETIKET_RENKLERI.items():
        st.markdown(
            f'<span class="tip-badge" '
            f'style="background:{renk}22; border:1px solid {renk}; color:{renk}">'
            f'{tip}</span>',
            unsafe_allow_html=True
        )


# ── ANA SAYFA ─────────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title">🔍 Veri Tipi Tahmin Sistemi</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Kural Tabanlı + ML Ensemble Hibrit Mimarisi ile '
    '12 Farklı Veri Tipi Tespiti</p>',
    unsafe_allow_html=True
)

# ── DOSYA YÜKLEME ─────────────────────────────────────────────────────────────
st.markdown("### 📂 Dosya Yükle")
yuklenen = st.file_uploader(
    "Excel veya CSV dosyasını buraya sürükleyin",
    type=DESTEKLENEN_FORMATLAR,
    help=f"Maksimum desteklenen boyut: {MAKS_DOSYA_BOYUTU_MB} MB",
    label_visibility="collapsed",
)

if yuklenen is not None:
    # Dosyayı oku
    with st.spinner("Dosya okunuyor..."):
        try:
            df = dosya_oku(yuklenen)
            st.session_state.yuklu_df = df
        except Exception as e:
            st.error(f"❌ Dosya okuma hatası: {e}")
            st.stop()

    st.success(f"✅ **{yuklenen.name}** başarıyla yüklendi!")

    # ── ÖN İZLEME ──────────────────────────────────────────────────────────
    st.markdown("---")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("📊 Toplam Satır", f"{len(df):,}")
    col_b.metric("📋 Kolon Sayısı", f"{len(df.columns)}")
    col_c.metric("📦 Toplam Hücre", f"{len(df) * len(df.columns):,}")
    col_d.metric("❓ Null Hücre", f"{df.isna().sum().sum():,}")

    st.markdown("#### 👁️ İlk 10 Satır")
    st.dataframe(df.head(10), use_container_width=True, height=300)

    # ── TAHMİN BUTONU ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🧠 Tahmin Yap")

    if st.button("▶ Tahmin Et", use_container_width=False):
        # Model yüklü değilse otomatik oluştur
        if st.session_state.model is None:
            st.session_state.model = HybridTahminSistemi()

        # ML gerekliyse ve eğitilmemişse uyar
        if mod == 'ml' and not st.session_state.model_egitildi:
            st.warning("⚠️ ML modu için sol panelden modeli eğitin!")
            st.stop()

        with st.spinner("Tahmin yapılıyor..."):
            model: HybridTahminSistemi = st.session_state.model
            sonuc = model.dosya_analiz_et(df, mod=mod, ml_model=ml_model_sec)
            st.session_state.sonuc_df = sonuc

    # ── SONUÇLAR ────────────────────────────────────────────────────────────
    if st.session_state.sonuc_df is not None:
        sonuc_df = st.session_state.sonuc_df
        st.markdown("---")
        st.markdown("## 📊 Tahmin Sonuçları")

        # ── GÖRSEL SONUÇ TABLOSU ──────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs(["🎨 Görsel Tablo", "📈 Grafikler", "⚙️ Model Bilgisi"])

        with tab1:
            st.markdown("#### 🔬 Kolon Durum Tablosu")

            # ── Plotly tablosu (HTML sorununu aşar, her Streamlit sürümünde çalışır) ──
            tip_renkleri_list  = [renk_getir(t) for t in sonuc_df['Tahmin Edilen Tip']]
            null_renk_list     = ['#f87171' if x > NULL_UYARI_ESIGI else '#4ade80'
                                  for x in sonuc_df['Null Oranı (%)']]
            conf_renk_list     = [renk_getir(t) for t in sonuc_df['Tahmin Edilen Tip']]

            fig_tablo = go.Figure(data=[go.Table(
                columnwidth=[160, 180, 140, 100, 100, 100],
                header=dict(
                    values=[
                        '<b>Kolon Adı</b>',
                        '<b>Tahmin Edilen Tip (% Güven)</b>',
                        '<b>Kaynak</b>',
                        '<b>Null Oranı (%)</b>',
                        '<b>Benzersiz</b>',
                        '<b>Doluluk (%)</b>',
                    ],
                    fill_color='rgba(109,40,217,0.12)',
                    font=dict(color='#4c1d95', size=13, family='Inter'),
                    align='left',
                    height=36,
                    line=dict(color='rgba(109,40,217,0.2)', width=1),
                ),
                cells=dict(
                    values=[
                        sonuc_df['Kolon Adı'],
                        [f"{t} (%{c})" for t, c in zip(sonuc_df['Tahmin Edilen Tip'], sonuc_df['Güven Skoru (%)'])],
                        sonuc_df['Kaynak'],
                        [f"%{v}" for v in sonuc_df['Null Oranı (%)']],
                        sonuc_df['Benzersiz Değer'],
                        [f"%{v}" for v in sonuc_df['Doluluk Oranı (%)']],
                    ],
                    fill_color=[
                        ['rgba(248,246,255,0.95)'] * len(sonuc_df),  # kolon adı
                        tip_renkleri_list,                             # tip — renkli
                        ['rgba(248,246,255,0.95)'] * len(sonuc_df),
                        null_renk_list,                                # null — kırmızı/yeşil
                        ['rgba(248,246,255,0.95)'] * len(sonuc_df),
                        ['rgba(248,246,255,0.95)'] * len(sonuc_df),
                    ],
                    font=dict(
                        color=[
                            '#1e1b4b',
                            ['#1e1b4b'] * len(sonuc_df),
                            '#6b7280',
                            ['#1e1b4b'] * len(sonuc_df),
                            '#6b7280',
                            '#5b21b6',
                        ],
                        size=13,
                        family='Inter',
                    ),
                    align='left',
                    height=34,
                    line=dict(color='rgba(109,40,217,0.1)', width=1),
                ),
            )])

            fig_tablo.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(t=10, b=10, l=0, r=0),
                height=max(280, 36 + 34 * len(sonuc_df) + 40),
            )
            st.plotly_chart(fig_tablo, use_container_width=True, key='tablo')

            # İndirme butonları
            st.markdown("---")
            st.markdown("#### ⬇️ Sonuçları İndir")
            c1, c2, c3 = st.columns([1, 1, 3])
            with c1:
                st.download_button(
                    label="📥 Excel İndir (.xlsx)",
                    data=excel_indir(sonuc_df),
                    file_name="tahmin_sonuclari.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            with c2:
                st.download_button(
                    label="📥 CSV İndir (.csv)",
                    data=csv_indir(sonuc_df),
                    file_name="tahmin_sonuclari.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        with tab2:
            st.markdown("#### 📊 Tip Dağılımı")

            # Pasta grafik — tip dağılımı
            tip_sayilari = sonuc_df['Tahmin Edilen Tip'].value_counts().reset_index()
            tip_sayilari.columns = ['Tip', 'Sayı']
            renkler = [renk_getir(t) for t in tip_sayilari['Tip']]

            fig_pie = go.Figure(data=[go.Pie(
                labels=tip_sayilari['Tip'],
                values=tip_sayilari['Sayı'],
                hole=0.5,
                marker=dict(colors=renkler, line=dict(color='#ffffff', width=2)),
                textinfo='label+percent',
                textfont=dict(color='#1e1b4b', size=13),
            )])
            fig_pie.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#374151', family='Inter'),
                showlegend=True,
                legend=dict(font=dict(color='#374151')),
                margin=dict(t=20, b=20, l=20, r=20),
                height=400,
            )
            st.plotly_chart(fig_pie, use_container_width=True, key='pie')

            # Null oranı bar grafiği
            st.markdown("#### 🚧 Kolon Null Oranları")
            null_renk = ['#f87171' if x > 20 else '#6ee7b7'
                         for x in sonuc_df['Null Oranı (%)']]
            fig_null = go.Figure(data=[go.Bar(
                x=sonuc_df['Kolon Adı'],
                y=sonuc_df['Null Oranı (%)'],
                marker_color=null_renk,
                text=[f"%{v}" for v in sonuc_df['Null Oranı (%)']],
                textposition='outside',
            )])
            fig_null.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(245,243,255,0.6)',
                font=dict(color='#374151', family='Inter'),
                xaxis=dict(tickfont=dict(color='#4b5563'), gridcolor='rgba(109,40,217,0.08)'),
                yaxis=dict(title='Null Oranı (%)', tickfont=dict(color='#4b5563'), gridcolor='rgba(109,40,217,0.08)'),
                margin=dict(t=20, b=80, l=20, r=20),
                height=380,
            )
            st.plotly_chart(fig_null, use_container_width=True, key='null_bar')

            # Güven skoru dağılımı
            st.markdown("#### 🎯 Güven Skoru Dağılımı")
            fig_conf = px.histogram(
                sonuc_df,
                x='Güven Skoru (%)',
                nbins=20,
                color_discrete_sequence=['#a78bfa'],
                template='plotly_white',
            )
            fig_conf.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(245,243,255,0.6)',
                font=dict(color='#374151', family='Inter'),
                xaxis=dict(gridcolor='rgba(109,40,217,0.08)'),
                yaxis=dict(gridcolor='rgba(109,40,217,0.08)'),
                margin=dict(t=20, b=40, l=20, r=20),
                height=320,
                yaxis_title='Kolon Sayısı',
            )
            st.plotly_chart(fig_conf, use_container_width=True, key='conf_hist')

            # Benzersiz değer sayısı — scatter
            st.markdown("#### 🔢 Benzersiz Değer vs Doluluk Oranı")
            fig_scatter = px.scatter(
                sonuc_df,
                x='Benzersiz Değer',
                y='Doluluk Oranı (%)',
                color='Tahmin Edilen Tip',
                color_discrete_map={t: renk_getir(t) for t in sonuc_df['Tahmin Edilen Tip'].unique()},
                hover_name='Kolon Adı',
                size='Güven Skoru (%)',
                size_max=25,
                template='plotly_white',
            )
            fig_scatter.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(245,243,255,0.6)',
                font=dict(color='#374151', family='Inter'),
                xaxis=dict(gridcolor='rgba(109,40,217,0.08)'),
                yaxis=dict(gridcolor='rgba(109,40,217,0.08)'),
                margin=dict(t=20, b=40, l=20, r=20),
                height=380,
            )
            st.plotly_chart(fig_scatter, use_container_width=True, key='scatter')

        with tab3:
            st.markdown("#### 🤖 Model Bilgisi")
            if st.session_state.model_egitildi and st.session_state.cv_sonuclari:
                cv = st.session_state.cv_sonuclari

                # Model doğruluk karşılaştırması — 4 model yan yana
                algo_listesi = list(cv.keys())
                cols = st.columns(len(algo_listesi))
                RENK_MAP = {
                    'Random Forest':     '#8b5cf6',
                    'Decision Tree':     '#34d399',
                    'Gradient Boosting': '#f97316',
                    'Voting Ensemble':   '#ec4899',
                }
                for algo, col in zip(algo_listesi, cols):
                    sonuc = cv[algo]
                    with col:
                        st.markdown(f"**{algo}**")
                        st.metric("Ortalama Doğruluk", f"%{sonuc['mean']}", f"±{sonuc['std']}")
                        renk = RENK_MAP.get(algo, '#8b5cf6')
                        fig_cv = go.Figure(data=[go.Bar(
                            x=[f"Fold {i+1}" for i in range(len(sonuc['scores']))],
                            y=sonuc['scores'],
                            marker_color=renk,
                            text=[f"%{s}" for s in sonuc['scores']],
                            textposition='outside',
                        )])
                        fig_cv.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(245,243,255,0.6)',
                            font=dict(color='#374151', family='Inter'),
                            yaxis=dict(range=[0, 115], tickfont=dict(color='#4b5563'), gridcolor='rgba(109,40,217,0.08)'),
                            xaxis=dict(tickfont=dict(color='#4b5563')),
                            margin=dict(t=10, b=40, l=20, r=20),
                            height=250,
                        )
                        st.plotly_chart(fig_cv, use_container_width=True, key=f'cv_{algo}')

                # Model karşılaştırma çubuk grafiği
                st.markdown("#### 📊 Model Doğruluk Karşılaştırması")
                fig_compare = go.Figure(data=[go.Bar(
                    x=algo_listesi,
                    y=[cv[a]['mean'] for a in algo_listesi],
                    marker_color=[RENK_MAP.get(a, '#8b5cf6') for a in algo_listesi],
                    text=[f"%{cv[a]['mean']}" for a in algo_listesi],
                    textposition='outside',
                    error_y=dict(
                        type='data',
                        array=[cv[a]['std'] for a in algo_listesi],
                        visible=True,
                        color='rgba(75,85,99,0.4)',
                    ),
                )])
                fig_compare.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(245,243,255,0.6)',
                    font=dict(color='#374151', family='Inter'),
                    yaxis=dict(range=[0, 115], title='Doğruluk (%)', tickfont=dict(color='#4b5563'), gridcolor='rgba(109,40,217,0.08)'),
                    xaxis=dict(tickfont=dict(color='#4b5563')),
                    margin=dict(t=20, b=40, l=40, r=20),
                    height=320,
                )
                st.plotly_chart(fig_compare, use_container_width=True, key='model_compare')

                # Feature importance
                st.markdown("#### 📌 Feature Importance (Random Forest)")
                model: HybridTahminSistemi = st.session_state.model
                fi_df = model.feature_importance_df().head(20)

                fig_fi = go.Figure(data=[go.Bar(
                    x=fi_df['Önem'],
                    y=fi_df.index,
                    orientation='h',
                    marker=dict(
                        color=fi_df['Önem'],
                        colorscale=[[0, '#c4b5fd'], [1, '#7c3aed']],
                        showscale=False,
                    ),
                    text=[f"{v:.3f}" for v in fi_df['Önem']],
                    textposition='outside',
                )])
                fig_fi.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(245,243,255,0.6)',
                    font=dict(color='#374151', family='Inter'),
                    xaxis=dict(title='Önem Skoru', tickfont=dict(color='#4b5563'), gridcolor='rgba(109,40,217,0.08)'),
                    yaxis=dict(tickfont=dict(color='#1e1b4b'), autorange='reversed'),
                    margin=dict(t=10, b=40, l=200, r=100),
                    height=520,
                )
                st.plotly_chart(fig_fi, use_container_width=True, key='feature_importance')
            else:
                st.markdown(
                    '<div class="info-box">ℹ️ Model henüz eğitilmedi. '
                    'Sol panelden "Modeli Eğit" butonuna tıklayın.</div>',
                    unsafe_allow_html=True
                )

else:
    # Karşılama ekranı
    st.markdown("---")
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown("""
        <div style="text-align:center; padding:3rem; background:rgba(109,40,217,0.05);
                    border:1.5px solid rgba(109,40,217,0.18); border-radius:20px;
                    box-shadow:0 4px 24px rgba(109,40,217,0.08);">
            <div style="font-size:4rem; margin-bottom:1rem;">📁</div>
            <h3 style="color:#6d28d9; margin-bottom:0.5rem;">Dosyanızı Yükleyin</h3>
            <p style="color:#6b7280;">CSV, Excel (.xlsx, .xls) formatlarını destekler.<br>
            Sürükle &amp; bırak veya dosya seçin.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🚀 Nasıl Çalışır?")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div style="background:rgba(99,102,241,0.07); border:1.5px solid rgba(99,102,241,0.2);
                    border-radius:16px; padding:1.5rem; text-align:center; height:200px;
                    box-shadow:0 2px 12px rgba(99,102,241,0.08);">
            <div style="font-size:2.5rem;">📤</div>
            <h4 style="color:#4f46e5;">1. Yükle</h4>
            <p style="color:#6b7280; font-size:0.9rem;">Excel veya CSV dosyanızı yükleyin.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div style="background:rgba(139,92,246,0.07); border:1.5px solid rgba(139,92,246,0.2);
                    border-radius:16px; padding:1.5rem; text-align:center; height:200px;
                    box-shadow:0 2px 12px rgba(139,92,246,0.08);">
            <div style="font-size:2.5rem;">🧠</div>
            <h4 style="color:#7c3aed;">2. Analiz Et</h4>
            <p style="color:#6b7280; font-size:0.9rem;">Hibrit sistem her kolonu analiz eder,
            güven skoru üretir.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div style="background:rgba(236,72,153,0.07); border:1.5px solid rgba(236,72,153,0.2);
                    border-radius:16px; padding:1.5rem; text-align:center; height:200px;
                    box-shadow:0 2px 12px rgba(236,72,153,0.08);">
            <div style="font-size:2.5rem;">📥</div>
            <h4 style="color:#db2777;">3. İndir</h4>
            <p style="color:#6b7280; font-size:0.9rem;">Sonuçları Excel veya CSV olarak indirin,
            grafiklerle inceleyin.</p>
        </div>
        """, unsafe_allow_html=True)
