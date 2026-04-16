"""
config.py — Merkezi Konfigürasyon
-----------------------------------
Projede kullanılan tüm sabit parametreler burada tanımlanır.
Bir değeri değiştirmek için yalnızca bu dosyayı düzenleyin.
"""

# ── MODEL HİPERPARAMETRELERİ ─────────────────────────────────────────────────
RF_N_ESTIMATORS     = 300    # Random Forest ağaç sayısı
RF_MAX_DEPTH        = 20     # Random Forest maks derinlik
RF_MIN_SAMPLES_LEAF = 2      # Yaprak başına min örnek
RF_RANDOM_STATE     = 42

DT_MAX_DEPTH        = 12     # Decision Tree maks derinlik
DT_MIN_SAMPLES_LEAF = 3
DT_RANDOM_STATE     = 42

GB_N_ESTIMATORS     = 200    # Gradient Boosting ağaç sayısı
GB_MAX_DEPTH        = 5
GB_LEARNING_RATE    = 0.1
GB_RANDOM_STATE     = 42

CV_FOLD             = 5      # Cross-validation fold sayısı

# ── EĞİTİM VERİSİ ────────────────────────────────────────────────────────────
SINIF_BASI_VARSAYILAN = 200  # Slider varsayılan değeri
SINIF_BASI_MIN        = 100
SINIF_BASI_MAX        = 500
SINIF_BASI_ADIM       = 50

# ── KURAL TABANLI EŞİKLER ────────────────────────────────────────────────────
SAYISAL_ESIK          = 0.95  # Bu oranda sayısal değer varsa → Sayısal tip
TARIH_ESIK            = 0.80  # Bu oranda tarih pattern eşleşirse → Tarih
HIBRIT_KURAL_ESIGI    = 0.90  # Kural bu kadar güvenliyse ML'e gerek yok
BOOLEAN_ESIK          = 0.90  # Boolean tespiti için minimum oran
EMAIL_ESIK            = 0.75  # E-posta tespiti için minimum oran
TELEFON_ESIK          = 0.75  # Telefon tespiti için minimum oran
URL_ESIK             = 0.70  # URL tespiti için minimum oran

# ── KATEGORİK ALGILAMA ───────────────────────────────────────────────────────
KATEGORIK_MAKS_BENZERSIZ   = 25    # Benzersiz değer bu sayının altındaysa düşük kardinalite
KATEGORIK_ORAN_ESIGI       = 0.05  # Benzersiz/toplam oranı bu değerin altındaysa küçük

# ── VERİ KALİTESİ ────────────────────────────────────────────────────────────
NULL_UYARI_ESIGI      = 20.0  # Null oranı bu %'nin üzerindeyse kırmızıya boyar (UI)

# ── STREAMLIT UI ─────────────────────────────────────────────────────────────
UYGULAMA_ADI          = "Veri Tipi Tahmin Sistemi"
UYGULAMA_IKONU        = "🔍"
DESTEKLENEN_FORMATLAR = ['csv', 'xlsx', 'xls']
MAKS_DOSYA_BOYUTU_MB  = 200

# ── ÇIKTI DOSYASI ────────────────────────────────────────────────────────────
VARSAYILAN_CIKTI_EXCEL = "tahmin_sonuclari.xlsx"
VARSAYILAN_CIKTI_CSV   = "tahmin_sonuclari.csv"
