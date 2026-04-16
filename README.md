# 🔍 Smart Type Classifier (Akıllı Veri Tipi Tahmin Sistemi)

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0+-FF4B4B.svg)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-1.4.0+-F7931E.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Bu proje, yapısal veri setlerindeki (CSV/Excel) kolonların gerçek veri tiplerini tespit eden, **kural tabanlı (rule-based) mantık ile modern makine öğrenmesini birleştiren profesyonel ve hibrit bir analiz aracıdır.** Yenilenmiş premium ve açık renkli (light) kurumsal arayüzü ile verilerinizi çok daha ferah bir ortamda analiz edebilirsiniz.

---

## 🚀 Öne Çıkan Özellikler

- **🧠 Hibrit Tahmin Motoru (Kural + ML)**: Önceden tanımlanmış pattern'leri (Regex/Mantıksal) algılamak için kurallar devrededir, ancak belirsiz durumlarda makine öğrenmesi algoritmaları devreye girerek en yüksek doğruluğu sağlar.
- **🌲 Çoklu ML Algoritması Destekleri**: Tahmin işlemi için sadece bir modele bağımlı kalmazsınız. Uygulama içerisinden **Random Forest, Gradient Boosting, Decision Tree** veya birleşik kararlar üreten **Voting Ensemble** kullanabilirsiniz.
- **🏗️ 21+ İleri Düzey Özellik Çıkarımı (Feature Extraction)**: Her bir data kolonundan 21 özel istatistiksel ve metin-mimari özellik (null dağılımı, karakter varyansı, yapısal boşluklar, benzersizlik orantısı vb.) çıkarılır.
- **🌈 Premium UI (Ferah & Pastel Tasarım)**: Streamlit ve Plotly altyapısıyla geliştirilmiş, soft pastel renklerin kullanıldığı (Gradient Mor, Turkuaz tonları vb.) yepyeni bir "Light Mode" arayüzü mevcuttur. Raporlamalarınızı profesyonel sunumlarda doğrudan kullanabileceğiniz görsel grafikler ve şık tablolar üretir.
- **🧬 Cihaz İçi Sentetik Eğitim Verisi**: Uygulamanızda halihazırda model yer almasa bile "Modeli Eğit" butonuyla gerçek dünya varyasyonlarına sahip sentetik veriler (Email formatında isimler, uluslararası telefon numaraları vb.) saniyeler içinde baştan kurgulanarak modelinize sıfırdan ve özel olarak eğitilir. Sistem çapraz doğrulama (K-Fold CV) sonuçlarını görselle destekler.
- **📥 İndirilebilir Sonuçlar**: Analizini yaptığınız veri şemalarının detaylarını .xlsx (Excel) veya .csv formatında hızlıca dışa aktarabilirsiniz.

---

## 📝 Tespit Edilebilen 12 Farklı Veri Tipi

Proje, temel veri bilimi tiplerinin yanı sıra spesifik regex kurallarıyla zenginleştirilmiş aşağıdaki 12 farklı sınıfı algılayabilmektedir:

| Tip | Açıklama |
| :--- | :--- |
| ✅ **Sayısal (Integer)** | Tam sayılar |
| ✅ **Sayısal (Float)** | Ondalıklı sayılar |
| ✅ **Kategorik** | Düşük kardinaliteye sahip yinelenen etiketler (örn. Ülke, Renk, Durum) |
| ✅ **Tarih** | Farklı formatlardaki uluslararası veya yerel gün bilgileri |
| ✅ **Boolean** | True/false, 1/0, evet/hayır bağlamlarını içeren değerler |
| ✅ **E-posta** | Karışık e-posta adresleri |
| ✅ **Telefon** | +90'lı, boşluklu, tireli çeşitli telefon numarası setleri |
| ✅ **URL** | http/https/www başlayan link formasyonları |
| ✅ **Para Birimi** | Sembolle veya sonuna eklenmiş yazılımsal kodla belirtilen cüzdan verileri ($, €, ₺, GBP) |
| ✅ **ID/Kod** | Benzersiz seri numaraları (Örn: PRD001, USR-4512) |
| ✅ **Metin** | Diğer kurala uymayan düz içerikler |
| ✅ **Boş** | Tümüyle Null olan kolonlar |

---

## 📂 Proje Yapısı

```text
veri-tipi-tahmin/
├── app.py                # Streamlit Arayüzü, Görseller ve Ana Akış Yönetimi
├── ml_model.py           # Hibrit ML Motoru Modelleri & Sentetik Veri Generatörü
├── feature_extractor.py  # 21 özelliğin analiz edilip vektörel yapıya hazırlandığı modül
├── config.py             # Eşik değerlerin / Model Parametrelerinin tutulduğu konfigürasyon dosyası
├── docs/                 # Detaylı teknik dökümantasyon klasörü
├── .streamlit/           # UI ayarları (tema vb.)
└── requirements.txt      # Gerekli bağımlılıklar
```

---

## 🛠️ Kurulum ve Çalıştırma

1. **Depoyu Klonlayın:**
   ```bash
   git clone https://github.com/kullaniciadi/veri-tipi-tahmin.git
   cd veri-tipi-tahmin
   ```

2. **Bağımlılıkları Yükle:**
   Projeyi çalıştırmadan önce terminal üzerinden gereken kütüphaneleri sisteminize çekin:
   ```bash
   pip install -r requirements.txt
   ```

3. **Uygulamayı Başlat:**
   Uygulamanın Streamlit arayüzünü çalıştırmak için:
   ```bash
   streamlit run app.py
   ```

---

## ⚙️ Konfigürasyon ve İnce Ayarlar

Özel durumlarınız var ise (örn: *E-posta eşik değerini %75'ten %60'a düşürmek* gibi) tüm modifikasyon ayarları `config.py` içerisinde merkeze alınmıştır. Random Forest ağaç sayıları, Gradient Boosting derinlik sınırları veya arayüz başlıkları sadece buradaki sayısal/metin değerler üzerinden değişmektedir, kompleks ML algoritmalarına dokunmanıza gerek kalmaz.

