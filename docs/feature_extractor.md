# 🧩 Feature Extractor Modülü (`feature_extractor.py`)

## 📌 Genel Bakış
Bu modül, veri tipi tahminleme (Data Type Inference) projesinin analitik tabanıdır. Sisteme veya arayüze yüklenen veri setindeki (DataFrame) her bir kolonun anatomisini çıkararak, makine öğrenmesi modellerinin anlayabileceği sayısal özelliklere (özellik vektörlerine) dönüştürür.

---

## 🏗️ Sınıf Yapısı: `FeatureExtractor`

Verilen pandas kolonunu tarar, boş (null) değerleri eler ve **40 boyutlu** özel istatistiksel ve semantik vektörler oluşturur. Bu boyutlar modelin eğitimindeki en önemli yapı taşlarıdır.

---

### ⚙️ Analiz Kapsamı (40+ Özellik)
Aşağıdaki ana başlıklar doğrultusunda kolonun tamamen matematiği çıkartılır:

1. **Temel İstatistikler:** Null oranı, benzersiz değer oranı (`entropy` bazlı), logaritmik benzersizlik.
2. **Metin ve Uzunluk Karakteristiği:** Ortalama, medyan, min/max uzunluklar ve standart sapma. Standart sapmanın `0` olması, kolonun "ID/Kod" sütunu olma ihtimalini güçlendirir.
3. **Sayısal Karakteristik:** Sayılaşabilme oranı, float tespiti, binlik ayraç (para formatı) tespiti, negatif sayı ve sıfır yoğunluğu.
4. **Semantik Pattern Analizi (v2):** 
   - **İleri Seviye Regex:** E-posta, URL, Uluslararası Telefon (+90, +1 vb.), IP Adresi ve HEX Renk kodları.
   - **Kurumsal Tipler:** Para birimi sembolleri (`$`, `€`, `₺`) ve benzersiz ID yapıları.
5. **Karakter Bileşimi:** Harf, rakam, boşluk ve özel karakter yoğunlukları. Büyük harf oranı ve kelime sayısı istatistikleri.
6. **Entropi Analizi:** Verinin ne kadar "kaotik" veya "düzenli" olduğunu ölçen Shannon Entropisi.

#### 📍 Ana Fonksiyonlar
* **`kolon_featureleri_cikart(self, kolon: pd.Series) -> dict`**: 40+ metriğin hesaplandığı fonksiyondur. Dict formatında sonuç döner.
* **`_tarih_mi(self, deger_str: str) -> bool`**: Karmaşık tarih formatlarını doğrulamak için kullanılan yardımcı fonksiyondur.

Böylece algoritma, okuduğu karmaşık ve anlamsız verilerin sadece harf değil, yapısal bir semantik (URL, Mail vb.) olduğu bilgisini anında yakalayabilir.