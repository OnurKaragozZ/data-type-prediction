"""
ML Modeli Modülü — Genişletilmiş v2
--------------------------------------
Random Forest + Decision Tree + Gradient Boosting + Voting Ensemble
Kural tabanlı sistem ile hibrit çalışır.

YENİ v2 ÖZELLİKLERİ:
- 10 veri tipi sınıfı (E-posta, URL, Telefon, Para Birimi, ID/Kod eklendi)
- Gradient Boosting modeli eklendi
- Voting Ensemble (RF + GB) desteklendi
- Kural tabanlı sistem önemli ölçüde güçlendirildi
- Sentetik veri üretimi gerçek dünya dağılımlarına uygun hale getirildi
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV
import re
import warnings

warnings.filterwarnings('ignore')

from feature_extractor import FeatureExtractor
from config import (
    RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF, RF_RANDOM_STATE,
    DT_MAX_DEPTH, DT_MIN_SAMPLES_LEAF, DT_RANDOM_STATE,
    GB_N_ESTIMATORS, GB_MAX_DEPTH, GB_LEARNING_RATE, GB_RANDOM_STATE,
    CV_FOLD,
    SAYISAL_ESIK, TARIH_ESIK, HIBRIT_KURAL_ESIGI,
    BOOLEAN_ESIK, EMAIL_ESIK, TELEFON_ESIK, URL_ESIK,
    KATEGORIK_MAKS_BENZERSIZ,
)


# ── ETIKET TANIMLARI ─────────────────────────────────────────────────────────
ETIKETLER = {
    'Sayısal (Integer)': 0,
    'Sayısal (Float)':   1,
    'Metin':             2,
    'Tarih':             3,
    'Kategorik':         4,
    'Boolean':           5,
    'Boş':               6,
    'E-posta':           7,
    'Telefon':           8,
    'URL':               9,
    'Para Birimi':       10,
    'ID/Kod':            11,
}

ETIKET_RENKLERI = {
    'Sayısal (Integer)': '#4ade80',   # yeşil
    'Sayısal (Float)':   '#34d399',   # açık yeşil
    'Metin':             '#60a5fa',   # mavi
    'Tarih':             '#f59e0b',   # sarı/turuncu
    'Kategorik':         '#a78bfa',   # mor
    'Boolean':           '#f87171',   # kırmızı
    'Boş':               '#6b7280',   # gri
    'E-posta':           '#fb923c',   # turuncu
    'Telefon':           '#38bdf8',   # açık mavi
    'URL':               '#2dd4bf',   # turkuaz
    'Para Birimi':       '#facc15',   # sarı-altın
    'ID/Kod':            '#e879f9',   # pembe-mor
}


# ── SENTETİK VERİ ÜRETİCİ ────────────────────────────────────────────────────
class SentetikVeriUretici:
    """
    Model eğitimi için sentetik etiketli veri üretir.
    Her tip için gerçek dünya dağılımlarına uygun kolonlar üretir.
    """

    def uret(self, n_per_class: int = 200) -> pd.DataFrame:
        ornekler = []
        rng = np.random.default_rng(seed=42)

        # ─ 1. Integer ───────────────────────────────────────────────
        for _ in range(n_per_class):
            boyut      = rng.integers(50, 500)
            null_oran  = rng.uniform(0, 0.15)
            alik = rng.integers(-100_000, 100_000, boyut).astype(str).tolist()
            values = [v if rng.random() > null_oran else None for v in alik]
            ornekler.append((pd.Series(values), 'Sayısal (Integer)'))

        # ─ 2. Float ─────────────────────────────────────────────────
        for _ in range(n_per_class):
            boyut     = rng.integers(50, 500)
            null_oran = rng.uniform(0, 0.15)
            ondalik   = rng.integers(1, 5)
            alik = [f"{rng.uniform(-10_000, 10_000):.{ondalik}f}" for _ in range(boyut)]
            values = [v if rng.random() > null_oran else None for v in alik]
            ornekler.append((pd.Series(values), 'Sayısal (Float)'))

        # ─ 3. Metin ─────────────────────────────────────────────────
        kelimeler = [
            'elma', 'araba', 'istanbul', 'proje', 'rapor', 'analiz',
            'sistem', 'veri', 'python', 'model', 'machine learning',
            'derin öğrenme', 'yapay zeka', 'doğal dil işleme',
            'açıklama', 'notlar', 'yorum', 'detay', 'bilgi',
        ]
        for _ in range(n_per_class):
            boyut = rng.integers(50, 500)
            c     = rng.integers(3, 10)
            values = [' '.join(list(rng.choice(kelimeler, c))) for _ in range(boyut)]
            ornekler.append((pd.Series(values), 'Metin'))

        # ─ 4. Tarih ─────────────────────────────────────────────────
        tarih_formatlari = [
            lambda: f"{rng.integers(1,29):02d}/{rng.integers(1,13):02d}/{rng.integers(2000,2026)}",
            lambda: f"{rng.integers(2000,2026)}-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}",
            lambda: f"{rng.integers(1,29):02d}.{rng.integers(1,13):02d}.{rng.integers(2000,2026)}",
            lambda: f"{rng.integers(2000,2026)}/{rng.integers(1,13):02d}/{rng.integers(1,29):02d}",
            lambda: f"{rng.integers(1,29):02d}-{rng.integers(1,13):02d}-{rng.integers(2000,2026)}",
        ]
        for _ in range(n_per_class):
            boyut = rng.integers(50, 500)
            fmt   = tarih_formatlari[rng.integers(len(tarih_formatlari))]
            values = [fmt() for _ in range(boyut)]
            ornekler.append((pd.Series(values), 'Tarih'))

        # ─ 5. Kategorik ─────────────────────────────────────────────
        kategoriler_listesi = [
            ['Erkek', 'Kadın'],
            ['Evet', 'Hayır', 'Belirtilmemiş'],
            ['Düşük', 'Orta', 'Yüksek'],
            ['A', 'B', 'C', 'D'],
            ['Aktif', 'Pasif', 'Beklemede'],
            ['Türkiye', 'Almanya', 'ABD', 'Fransa', 'İngiltere'],
            ['Kırmızı', 'Mavi', 'Yeşil', 'Sarı'],
            ['Bronze', 'Silver', 'Gold', 'Platinum'],
            ['1.Sınıf', '2.Sınıf', '3.Sınıf', '4.Sınıf'],
        ]
        for _ in range(n_per_class):
            boyut     = rng.integers(50, 500)
            kategoriler = kategoriler_listesi[rng.integers(len(kategoriler_listesi))]
            values    = list(rng.choice(kategoriler, boyut))
            ornekler.append((pd.Series(values), 'Kategorik'))

        # ─ 6. Boolean ───────────────────────────────────────────────
        bool_setleri = [
            ['True', 'False'],
            ['1', '0'],
            ['true', 'false'],
            ['t', 'f'],
            ['evet', 'hayır'],
            ['yes', 'no'],
        ]
        for _ in range(n_per_class):
            boyut    = rng.integers(50, 500)
            bool_set = bool_setleri[rng.integers(len(bool_setleri))]
            values   = list(rng.choice(bool_set, boyut))
            ornekler.append((pd.Series(values), 'Boolean'))

        # ─ 7. Boş ───────────────────────────────────────────────────
        for _ in range(n_per_class):
            boyut  = rng.integers(50, 200)
            values = [None] * boyut
            ornekler.append((pd.Series(values), 'Boş'))

        # ─ 8. E-posta ───────────────────────────────────────────────
        isimler    = ['ali', 'veli', 'ayse', 'mehmet', 'john', 'jane', 'user', 'admin', 'info']
        domenler   = ['gmail.com', 'yahoo.com', 'hotmail.com', 'outlook.com', 'example.com', 'company.org']
        for _ in range(n_per_class):
            boyut  = rng.integers(50, 300)
            values = [
                f"{isimler[rng.integers(len(isimler))]}{rng.integers(1,999)}@{domenler[rng.integers(len(domenler))]}"
                for _ in range(boyut)
            ]
            ornekler.append((pd.Series(values), 'E-posta'))

        # ─ 9. Telefon ───────────────────────────────────────────────
        tel_formatlari = [
            lambda: f"+90 {rng.integers(500,599)} {rng.integers(100,999)} {rng.integers(10,99)} {rng.integers(10,99)}",
            lambda: f"0{rng.integers(500,599)}-{rng.integers(100,999)}-{rng.integers(10,99)}-{rng.integers(10,99)}",
            lambda: f"+1-{rng.integers(200,999)}-{rng.integers(100,999)}-{rng.integers(1000,9999)}",
            lambda: f"({rng.integers(200,999)}) {rng.integers(100,999)}-{rng.integers(1000,9999)}",
            lambda: f"+44 {rng.integers(7000,7999)} {rng.integers(100000,999999)}",
        ]
        for _ in range(n_per_class):
            boyut = rng.integers(50, 300)
            fmt   = tel_formatlari[rng.integers(len(tel_formatlari))]
            values = [fmt() for _ in range(boyut)]
            ornekler.append((pd.Series(values), 'Telefon'))

        # ─ 10. URL ──────────────────────────────────────────────────
        protokoller = ['https://', 'http://', 'www.']
        siteler     = ['google.com', 'github.com', 'example.org', 'openai.com', 'stackoverflow.com']
        yollar      = ['/path/to/page', '/products/123', '/api/v2/data', '/about', '/contact', '']
        for _ in range(n_per_class):
            boyut  = rng.integers(50, 300)
            values = [
                f"{protokoller[rng.integers(len(protokoller))]}{siteler[rng.integers(len(siteler))]}{yollar[rng.integers(len(yollar))]}"
                for _ in range(boyut)
            ]
            ornekler.append((pd.Series(values), 'URL'))

        # ─ 11. Para Birimi ──────────────────────────────────────────
        semboller = ['$', '€', '£', '₺', '¥', '']
        for _ in range(n_per_class):
            boyut = rng.integers(50, 300)
            values = []
            for _ in range(boyut):
                sembol = semboller[rng.integers(len(semboller))]
                miktar = rng.uniform(0.01, 100_000)
                ondalik = rng.integers(0, 3)
                if sembol:
                    values.append(f"{sembol}{miktar:.{ondalik}f}")
                else:
                    values.append(f"{miktar:.{ondalik}f} {rng.choice(['USD', 'EUR', 'TRY', 'GBP'])}")
            ornekler.append((pd.Series(values), 'Para Birimi'))

        # ─ 12. ID/Kod ───────────────────────────────────────────────
        id_formatlari = [
            lambda: f"{rng.integers(100000, 9999999)}",          # pure numeric ID
            lambda: f"USR-{rng.integers(1000, 99999)}",          # prefixed
            lambda: f"{''.join([chr(rng.integers(65,91)) for _ in range(2)])}{rng.integers(10000,99999)}",  # AA12345
            lambda: f"PRD{rng.integers(100,9999):04d}",
            lambda: f"ID_{rng.integers(10000,999999)}",
        ]
        for _ in range(n_per_class):
            boyut = rng.integers(50, 300)
            fmt   = id_formatlari[rng.integers(len(id_formatlari))]
            values = [fmt() for _ in range(boyut)]
            ornekler.append((pd.Series(values), 'ID/Kod'))

        # ── Feature çıkarımı ─────────────────────────────────────────
        extractor = FeatureExtractor()
        satirlar  = []
        for seri, etiket in ornekler:
            feats            = extractor.kolon_featureleri_cikart(seri)
            feats['etiket']  = etiket
            satirlar.append(feats)

        return pd.DataFrame(satirlar)


# ── HİBRİT TAHMİN SİSTEMİ ────────────────────────────────────────────────────
class HybridTahminSistemi:
    """
    Kural tabanlı + ML Ensemble hibrit veri tipi tahmin sistemi.
    Desteklenen tipler: Integer, Float, Metin, Tarih, Kategorik, Boolean,
                        Boş, E-posta, Telefon, URL, Para Birimi, ID/Kod
    """

    def __init__(self):
        self.extractor = FeatureExtractor()

        self.rf_model = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            class_weight='balanced',
            random_state=RF_RANDOM_STATE,
            n_jobs=-1,
        )
        self.dt_model = DecisionTreeClassifier(
            max_depth=DT_MAX_DEPTH,
            min_samples_leaf=DT_MIN_SAMPLES_LEAF,
            class_weight='balanced',
            random_state=DT_RANDOM_STATE,
        )
        self.gb_model = HistGradientBoostingClassifier(
            max_iter=GB_N_ESTIMATORS,
            max_depth=GB_MAX_DEPTH,
            learning_rate=GB_LEARNING_RATE,
            random_state=GB_RANDOM_STATE,
        )
        # Voting ensemble (RF + HistGB)
        self.ensemble_model = VotingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(
                    n_estimators=RF_N_ESTIMATORS,
                    max_depth=RF_MAX_DEPTH,
                    min_samples_leaf=RF_MIN_SAMPLES_LEAF,
                    class_weight='balanced',
                    random_state=RF_RANDOM_STATE,
                    n_jobs=-1,
                )),
                ('gb', HistGradientBoostingClassifier(
                    max_iter=GB_N_ESTIMATORS,
                    max_depth=GB_MAX_DEPTH,
                    learning_rate=GB_LEARNING_RATE,
                    random_state=GB_RANDOM_STATE,
                )),
            ],
            voting='soft',
        )

        self.label_encoder = LabelEncoder()
        self.egitildi      = False
        self._cv_sonuclari = {}

    # ── EĞİTİM ───────────────────────────────────────────────────────────────
    def egit(self, n_per_class: int = 200) -> dict:
        uretici = SentetikVeriUretici()
        df      = uretici.uret(n_per_class=n_per_class)

        X = df.drop(columns=['etiket'])
        y = self.label_encoder.fit_transform(df['etiket'])

        skf = StratifiedKFold(n_splits=CV_FOLD, shuffle=True, random_state=42)

        # Tüm modelleri eğit
        self.rf_model.fit(X, y)
        self.dt_model.fit(X, y)
        self.gb_model.fit(X, y)
        self.ensemble_model.fit(X, y)

        # Cross-validation
        def cv_hesapla(model, isim):
            scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy', n_jobs=-1)
            return {
                'mean':   round(scores.mean() * 100, 2),
                'std':    round(scores.std() * 100, 2),
                'scores': [round(s * 100, 2) for s in scores.tolist()],
            }

        self._cv_sonuclari = {
            'Random Forest':       cv_hesapla(self.rf_model, 'RF'),
            'Decision Tree':       cv_hesapla(self.dt_model,  'DT'),
            'Gradient Boosting':   cv_hesapla(self.gb_model,  'GB'),
            'Voting Ensemble':     cv_hesapla(self.ensemble_model, 'ENS'),
        }

        self._feature_importance = dict(zip(X.columns, self.rf_model.feature_importances_))
        self.feature_cols        = list(X.columns)
        self.egitildi            = True
        return self._cv_sonuclari

    def cv_sonuclari(self) -> dict:
        return self._cv_sonuclari

    def feature_importance_df(self) -> pd.DataFrame:
        if not self.egitildi:
            return pd.DataFrame()
        return (
            pd.DataFrame.from_dict(self._feature_importance, orient='index', columns=['Önem'])
            .sort_values('Önem', ascending=False)
        )

    # ── KURAL TABANLI TAHMİN ─────────────────────────────────────────────────
    def _kural_tabanli_tahmin(self, kolon: pd.Series):
        """
        Güçlendirilmiş kural tabanlı tahmin.
        Yüksek güven varsa ML'e gerek kalmadan doğrudan döner.
        Returns: (tahmin_str | None, confidence_float)
        """
        temiz = kolon.dropna()
        n     = len(temiz)

        if n == 0:
            return 'Boş', 1.0

        str_degerler = temiz.astype(str).str.strip()
        str_lower    = str_degerler.str.lower()

        # ── Boolean (önce kontrol et — küçük set) ─────────────────────
        bool_set = {'true', 'false', '1', '0', 'evet', 'hayır', 'yes', 'no', 't', 'f'}
        benzersiz_lower = set(str_lower.unique())
        if benzersiz_lower.issubset(bool_set) and len(benzersiz_lower) <= 3:
            return 'Boolean', 1.0

        # ── E-posta ───────────────────────────────────────────────────
        email_pat = re.compile(r'^[\w\.\+\-]+@[\w\-]+\.[\w\.]{2,}$', re.IGNORECASE)
        email_oran = str_degerler.apply(lambda x: bool(email_pat.match(x))).mean()
        if email_oran >= EMAIL_ESIK:
            return 'E-posta', round(email_oran, 3)

        # ── URL ───────────────────────────────────────────────────────
        url_pat = re.compile(r'^(https?://|www\.)[\S]+$', re.IGNORECASE)
        url_oran = str_degerler.apply(lambda x: bool(url_pat.match(x))).mean()
        if url_oran >= URL_ESIK:
            return 'URL', round(url_oran, 3)

        # ── Tarih (önce kontrol et — ISO tarihler telefonu/sayısalı tetikleyebilir)
        tarih_sayisi = str_degerler.apply(self._tarih_kontrol).sum()
        if tarih_sayisi / n >= TARIH_ESIK:
            return 'Tarih', round(tarih_sayisi / n, 3)

        # ── Telefon ───────────────────────────────────────────────────
        tel_pat = re.compile(
            r'^(\+?\d{1,3}[\s\-]?)?(\(?\d{2,4}\)?[\s\-]?)?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}$',
            re.IGNORECASE
        )
        tel_oran = str_degerler.apply(lambda x: bool(tel_pat.match(x))).mean()
        if tel_oran >= TELEFON_ESIK:
            return 'Telefon', round(tel_oran, 3)

        # ── Para Birimi ─────────────────────────────────────────────
        para_pat = re.compile(r'^[\$€£₺¥]?\s*\d[\d\.,]*\s*[\$€£₺¥]?$')
        sembol_var = str_degerler.str.contains(r'[\$€£₺¥]', regex=True).mean()
        if sembol_var >= 0.7:
            return 'Para Birimi', round(float(sembol_var), 3)

        # ── Sayısal ──────────────────────────────────────────────────
        sayisal    = pd.to_numeric(temiz, errors='coerce')
        say_oran   = sayisal.notna().mean()
        if say_oran >= SAYISAL_ESIK:
            float_sayi = sayisal.dropna().apply(lambda x: float(x) != int(float(x))).sum()
            if float_sayi == 0:
                return 'Sayısal (Integer)', round(say_oran, 3)
            else:
                return 'Sayısal (Float)', round(say_oran, 3)

        # Kural belirleyemedi
        return None, 0.0

    def _tarih_kontrol(self, deger_str: str) -> bool:
        PATTERNLER = [
            r'^\d{2}/\d{2}/\d{4}$', r'^\d{4}-\d{2}-\d{2}$',
            r'^\d{2}\.\d{2}\.\d{4}$', r'^\d{4}/\d{2}/\d{2}$',
            r'^\d{2}-\d{2}-\d{4}$',
        ]
        s = str(deger_str).strip()
        for p in PATTERNLER:
            if re.match(p, s):
                return True
        try:
            pd.to_datetime(deger_str, dayfirst=True)
            return True
        except Exception:
            return False

    # ── ML TAHMİN ────────────────────────────────────────────────────────────
    def _ml_tahmin(self, kolon: pd.Series, model='rf'):
        if not self.egitildi:
            raise RuntimeError("Model eğitilmedi.")

        features = self.extractor.kolon_featureleri_cikart(kolon)
        X        = pd.DataFrame([features])[self.feature_cols]

        model_map = {
            'rf':  self.rf_model,
            'dt':  self.dt_model,
            'gb':  self.gb_model,
            'ens': self.ensemble_model,
        }
        aktif_model = model_map.get(model, self.rf_model)

        idx    = aktif_model.predict(X)[0]
        proba  = aktif_model.predict_proba(X)[0]
        tahmin = self.label_encoder.inverse_transform([idx])[0]
        return tahmin, round(float(proba.max()), 4)

    # ── ANA TAHMİN METHODu ───────────────────────────────────────────────────
    def tahmin_et(self, kolon: pd.Series, mod: str = 'hybrid', ml_model: str = 'rf') -> dict:
        if mod == 'kural':
            tahmin, conf = self._kural_tabanli_tahmin(kolon)
            return {
                'tahmin':     tahmin or 'Metin',
                'confidence': conf or 0.5,
                'mod':        'kural',
                'kaynak':     'Kural Tabanlı',
            }

        if mod == 'ml':
            tahmin, conf = self._ml_tahmin(kolon, model=ml_model)
            return {
                'tahmin':     tahmin,
                'confidence': conf,
                'mod':        'ml',
                'kaynak':     f'ML ({ml_model.upper()})',
            }

        # Hibrit: önce kural, yetmezse ML
        kural_tahmin, kural_conf = self._kural_tabanli_tahmin(kolon)
        if kural_tahmin and kural_conf >= HIBRIT_KURAL_ESIGI:
            return {
                'tahmin':     kural_tahmin,
                'confidence': kural_conf,
                'mod':        'hybrid',
                'kaynak':     'Kural Tabanlı',
            }

        if self.egitildi:
            ml_tahmin, ml_conf = self._ml_tahmin(kolon, model=ml_model)
            # Kural kısmen güvenliyse iki skoru karşılaştır
            if kural_tahmin and kural_conf > ml_conf:
                return {
                    'tahmin':     kural_tahmin,
                    'confidence': kural_conf,
                    'mod':        'hybrid',
                    'kaynak':     'Kural Tabanlı',
                }
            return {
                'tahmin':     ml_tahmin,
                'confidence': ml_conf,
                'mod':        'hybrid',
                'kaynak':     f'ML ({ml_model.upper()})',
            }

        return {
            'tahmin':     kural_tahmin or 'Metin',
            'confidence': kural_conf,
            'mod':        'hybrid',
            'kaynak':     'Kural Tabanlı',
        }

    # ── DOSYA ANALİZİ ────────────────────────────────────────────────────────
    def dosya_analiz_et(
        self,
        df: pd.DataFrame,
        mod: str = 'hybrid',
        ml_model: str = 'rf',
    ) -> pd.DataFrame:
        sonuclar = []
        for col in df.columns:
            t = self.tahmin_et(df[col], mod=mod, ml_model=ml_model)
            sonuclar.append({
                'Kolon Adı':         col,
                'Tahmin Edilen Tip': t['tahmin'],
                'Güven Skoru (%)':   round(t['confidence'] * 100, 1),
                'Kaynak':            t['kaynak'],
                'Toplam Değer':      len(df[col]),
                'Null Sayısı':       int(df[col].isna().sum()),
                'Null Oranı (%)':    round(df[col].isna().mean() * 100, 1),
                'Benzersiz Değer':   int(df[col].nunique()),
                'Doluluk Oranı (%)': round(df[col].notna().mean() * 100, 1),
            })
        return pd.DataFrame(sonuclar)
