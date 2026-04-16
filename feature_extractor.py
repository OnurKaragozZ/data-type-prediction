"""
Feature Extractor Modülü — Genişletilmiş v2
--------------------------------------------
Her kolon için makine öğrenmesi modelinde kullanılacak
zengin özellikler (features) çıkarır.

YENİ v2 ÖZELLİKLERİ:
- E-posta, URL, Telefon, Para Birimi, ID/Kod pattern tespiti
- Daha ayrıntılı karakter yoğunluğu analizleri
- Entropi tabanlı unique-ratio özelliği
- Noktalama işareti oranları
"""

import pandas as pd
import numpy as np
import re
import math

from config import KATEGORIK_MAKS_BENZERSIZ, KATEGORIK_ORAN_ESIGI


class FeatureExtractor:
    """
    Bir DataFrame kolonundan sayısal özellikler çıkarır.
    Bu özellikler ML modeli tarafından veri tipini tahmin etmek için kullanılır.
    """

    # ── PATTERN TANIMLARI ──────────────────────────────────────────────────────
    TARIH_PATTERNLERI = [
        r'^\d{2}/\d{2}/\d{4}$',    # 01/12/2023
        r'^\d{4}-\d{2}-\d{2}$',    # 2023-12-01
        r'^\d{2}\.\d{2}\.\d{4}$',  # 01.12.2023
        r'^\d{4}/\d{2}/\d{2}$',    # 2023/12/01
        r'^\d{2}-\d{2}-\d{4}$',    # 01-12-2023
        r'^\d{4}\.\d{2}\.\d{2}$',  # 2023.01.12
        r'^\d{2}/\d{2}/\d{2}$',    # 01/12/23
        r'^\d{1,2}\s+\w+\s+\d{4}$',# 1 January 2023
    ]

    # Boolean olabilecek değer seti — SADECE kesin bool değerleri
    BOOLEAN_DEGERLER = {
        'true', 'false',
        '1', '0',
        'evet', 'hayır',
        'yes', 'no',
        't', 'f',
    }

    EMAIL_PATTERN     = re.compile(r'^[\w\.\+\-]+@[\w\-]+\.[\w\.]{2,}$', re.IGNORECASE)
    URL_PATTERN       = re.compile(r'^(https?://|www\.)[\S]+$', re.IGNORECASE)
    TELEFON_PATTERN   = re.compile(
        r'^(\+?\d{1,3}[\s\-]?)?'           # ülke kodu
        r'(\(?\d{2,4}\)?[\s\-]?)?'         # alan kodu
        r'\d{3}[\s\-]?\d{2}[\s\-]?\d{2}'  # numara
        r'(\s?(x|ext)\.?\s?\d{1,5})?$',   # dahili
        re.IGNORECASE
    )
    PARA_PATTERN      = re.compile(r'^[\$€£₺¥]?\s*\d[\d\.,]*\s*[\$€£₺¥]?$')
    ID_PATTERN        = re.compile(r'^[A-Z]{1,5}[-_]?\d{3,}$|^\d{5,}$|^[A-Z0-9]{6,20}$')
    IP_PATTERN        = re.compile(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$')
    HEX_PATTERN       = re.compile(r'^#?[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$')  # renk kodu / hash

    def kolon_featureleri_cikart(self, kolon: pd.Series) -> dict:
        """
        Bir kolondan ML modeli için kapsamlı özellik vektörü çıkarır.
        """
        temiz = kolon.dropna()
        n = len(temiz)

        if n == 0:
            return self._bos_feature_vektoru()

        str_degerler = temiz.astype(str).str.strip()
        str_lower    = str_degerler.str.lower()

        features = {}

        # ── TEMEL İSTATİSTİKLER ───────────────────────────────────────────────
        features['null_orani']           = kolon.isna().mean()
        features['benzersiz_sayi']       = int(temiz.nunique())
        features['benzersiz_oran']       = temiz.nunique() / n
        features['toplam_deger_sayisi']  = n

        # Normalize benzersiz sayı (log-scale)
        features['log_benzersiz']        = math.log1p(temiz.nunique())

        # ── METİN / UZUNLUK ──────────────────────────────────────────────────
        uzunluklar = str_degerler.str.len()
        features['ort_uzunluk']          = uzunluklar.mean()
        features['max_uzunluk']          = uzunluklar.max()
        features['min_uzunluk']          = uzunluklar.min()
        features['uzunluk_std']          = uzunluklar.std(ddof=0)
        features['uzunluk_tutarli']      = 1 if uzunluklar.std(ddof=0) == 0 else 0
        features['medyan_uzunluk']       = uzunluklar.median()

        # ── SAYISAL ──────────────────────────────────────────────────────────
        sayisal = pd.to_numeric(temiz, errors='coerce')
        sayisal_sayisi = sayisal.notna().sum()
        features['sayisal_oran']         = sayisal_sayisi / n

        # Float tespiti
        nokta_iceren = str_degerler.str.fullmatch(r'\-?\d+\.\d+').sum()
        features['float_oran']           = nokta_iceren / n

        # Para formatı (1.234,56 / 1,234.56)
        virgul_nokta = str_degerler.str.match(r'^\-?\d{1,3}([,\.]\d{3})*([,\.]\d{1,9})?$').sum()
        features['binlik_ayrac_oran']    = virgul_nokta / n

        # Negatif sayı
        features['negatif_sayi_orani']   = str_degerler.str.match(r'^\-\d').sum() / n

        # Sıfır oranı (ID gibi büyük sayılarda sıfır olmaz)
        try:
            sifir_orani = (sayisal.dropna() == 0).mean()
        except Exception:
            sifir_orani = 0.0
        features['sifir_orani']          = sifir_orani

        # ── BOOLEAN ──────────────────────────────────────────────────────────
        bool_eslesen = str_lower.isin(self.BOOLEAN_DEGERLER).sum()
        features['boolean_oran']         = bool_eslesen / n
        benzersiz_lower = set(str_lower.unique())
        features['sadece_bool']          = 1 if benzersiz_lower.issubset(self.BOOLEAN_DEGERLER) else 0
        features['max2_deger']           = 1 if temiz.nunique() <= 2 else 0

        # ── TARİH ────────────────────────────────────────────────────────────
        tarih_eslesen = str_degerler.apply(self._tarih_mi).sum()
        features['tarih_oran']           = tarih_eslesen / n
        yil_iceren = str_degerler.str.contains(r'\b(19|20)\d{2}\b', regex=True).sum()
        features['yil_iceren_oran']      = yil_iceren / n
        ayirac_ort = str_degerler.str.count(r'[/\-\.]').mean()
        features['ayirac_yogunlugu']     = ayirac_ort

        # ── KATEGORİK ────────────────────────────────────────────────────────
        features['dusuk_kardinalite']    = 1 if temiz.nunique() < KATEGORIK_MAKS_BENZERSIZ else 0
        features['kucuk_benzersiz_oran'] = 1 if (temiz.nunique() / n) < KATEGORIK_ORAN_ESIGI else 0

        # ── E-POSTA ──────────────────────────────────────────────────────────
        email_sayisi = str_degerler.apply(lambda x: bool(self.EMAIL_PATTERN.match(x))).sum()
        features['email_oran']           = email_sayisi / n
        features['at_isareti_oran']      = str_degerler.str.contains('@', regex=False).sum() / n

        # ── URL ───────────────────────────────────────────────────────────────
        url_sayisi = str_degerler.apply(lambda x: bool(self.URL_PATTERN.match(x))).sum()
        features['url_oran']             = url_sayisi / n

        # ── TELEFON ───────────────────────────────────────────────────────────
        telefon_sayisi = str_degerler.apply(lambda x: bool(self.TELEFON_PATTERN.match(x))).sum()
        features['telefon_oran']         = telefon_sayisi / n

        # ── PARA BİRİMİ ──────────────────────────────────────────────────────
        para_sayisi = str_degerler.apply(lambda x: bool(self.PARA_PATTERN.match(x))).sum()
        features['para_oran']            = para_sayisi / n
        para_sembol = str_degerler.str.contains(r'[\$€£₺¥]', regex=True).sum()
        features['para_sembol_orani']    = para_sembol / n

        # ── ID / KOD ─────────────────────────────────────────────────────────
        id_sayisi = str_degerler.apply(lambda x: bool(self.ID_PATTERN.match(x))).sum()
        features['id_oran']              = id_sayisi / n

        # ── IP ADRESİ ─────────────────────────────────────────────────────────
        ip_sayisi = str_degerler.apply(lambda x: bool(self.IP_PATTERN.match(x))).sum()
        features['ip_oran']              = ip_sayisi / n

        # ── HEX / RENK KODU ──────────────────────────────────────────────────
        hex_sayisi = str_degerler.apply(lambda x: bool(self.HEX_PATTERN.match(x))).sum()
        features['hex_oran']             = hex_sayisi / n

        # ── KARAKTER BİLEŞİMİ ─────────────────────────────────────────────────
        harf_iceren = str_degerler.str.contains(r'[a-zA-ZğüşıöçĞÜŞİÖÇ]').sum()
        features['harf_iceren_oran']     = harf_iceren / n

        ozel_kar = str_degerler.str.contains(r'[^a-zA-Z0-9ğüşıöçĞÜŞİÖÇ\s\-_\./,@]').sum()
        features['ozel_karakter_orani']  = ozel_kar / n

        bosluk_iceren = str_degerler.str.contains(r'\s').sum()
        features['bosluk_iceren_oran']   = bosluk_iceren / n

        # Ortalama kelime sayısı
        features['ort_kelime_sayisi']    = str_degerler.str.split().str.len().mean()

        # Büyük harf oranı
        features['buyuk_harf_orani']     = str_degerler.str.count(r'[A-ZĞÜŞİÖÇ]').sum() / max(1, str_degerler.str.len().sum())

        # Rakam yoğunluğu (rakam sayısı / toplam karakter)
        features['rakam_yogunlugu']      = str_degerler.str.count(r'\d').sum() / max(1, str_degerler.str.len().sum())

        # ── ENTROPI (uniq çeşitlilik ölçüsü) ─────────────────────────────────
        try:
            frekans = temiz.value_counts(normalize=True)
            entropi = -np.sum(frekans * np.log2(frekans + 1e-10))
            features['entropi']          = round(float(entropi), 4)
        except Exception:
            features['entropi']          = 0.0

        return features

    # ─────────────────────────────────────────────────────────────────────────
    def _tarih_mi(self, deger_str: str) -> bool:
        """Bir string değerin tarih formatında olup olmadığını kontrol eder."""
        s = str(deger_str).strip()
        for pattern in self.TARIH_PATTERNLERI:
            if re.match(pattern, s):
                return True
        try:
            pd.to_datetime(s, dayfirst=True)
            return True
        except Exception:
            return False

    def _bos_feature_vektoru(self) -> dict:
        """Tamamen boş kolonlar için sıfır feature vektörü."""
        dummy = pd.Series(['dummy'])
        feats = {}
        # Hepsini sıfır yap
        for k in self.kolon_featureleri_cikart(dummy).keys():
            feats[k] = 0.0
        feats['null_orani'] = 1.0
        return feats

    def feature_isimleri(self) -> list:
        """Tüm feature isimlerini döndürür."""
        dummy = pd.Series(['sample', '1', '2023-01-01'])
        return list(self.kolon_featureleri_cikart(dummy).keys())
