# ⚙️ Konfigürasyon Modülü (`config.py`)

## 📌 Genel Bakış
Bu modül, projenin merkezi ayar dosyasıdır. Makine öğrenmesi hiperparametrelerinden, kural tabanlı sistemin karar eşiklerine ve Streamlit arayüz ayarlarına kadar tüm sabit değişkenler burada tutulur. 

Sistemin davranışını değiştirmek istendiğinde, ana kodlara dokunulmadan sadece bu dosya üzerinden güvenli bir şekilde güncelleme yapılabilir.

---

## 🛠️ Konfigürasyon Kategorileri

### 1. 🤖 Model Hiperparametreleri
Makine öğrenmesi algoritmalarının (Random Forest, Decision Tree, Gradient Boosting) öğrenme kapasitesini ve karmaşıklığını belirleyen ayarlardır.
* **`RF_N_ESTIMATORS` (300):** Random Forest içindeki karar ağacı sayısı. Yüksek olması performansı artırır ancak eğitimi yavaşlatır.
* **`RF_MAX_DEPTH` (20) & `DT_MAX_DEPTH` (12) & `GB_MAX_DEPTH` (5):** Ağaçların maksimum derinliği. Aşırı öğrenmeyi engellemek için sınırlandırılmıştır.
* **`GB_LEARNING_RATE` (0.1):** Gradient Boosting için öğrenme katsayısı.
* **`CV_FOLD` (5):** Çapraz doğrulama (Cross-Validation) aşamasında verinin kaç parçaya bölüneceğini belirler.

### 2. 📊 Eğitim Verisi Ayarları
Sentetik veri üreticisi çalışırken her bir veri tipi (12 farklı sınıf) için üretilecek örnek sayısının UI taraflı sınırlarını belirler.
* **`SINIF_BASI_VARSAYILAN` (200):** Varsayılan olarak her sınıf için üretilecek sentetik satır/kolon serisi sayısı.
* Limitler ve adımlar: `SINIF_BASI_MIN` (100), `SINIF_BASI_MAX` (500), `SINIF_BASI_ADIM` (50).

### 3. ⚖️ Kural Tabanlı Eşikler (Thresholds)
Kural tabanlı (Hybrid) sistemin veriye bakarak karar verirken referans aldığı minimum tolerans sınırlarıdır.
* **`SAYISAL_ESIK` (0.95):** "%95 oranında sayısal" => Doğrudan Sayısal tipi atanır.
* **`TARIH_ESIK` (0.80):** "%80 oranında tarih uyuşması" => Tarih
* **`EMAIL_ESIK` (0.75), `TELEFON_ESIK` (0.75), `URL_ESIK` (0.70):** Yüksek regex doğruluk oranlarına sahip yeni özel veri tipleri için minimum güven skorları.
* **`HIBRIT_KURAL_ESIGI` (0.90):** Kural tabanlı sistemden dönen kararın güven skoru %90 ve üzerindeyse makine öğrenmesi modeli pas geçilir. Bu durum sistemi önemli ölçüde hızlandırır.

### 4. 🏷️ Kategorik Veri Algılama 
Kardinalite bazlı kategorik tip atama eşikleri:
* **`KATEGORIK_MAKS_BENZERSIZ` (25):** Benzersiz eleman (unique) sayısı bu değerden azsa metinsel/sayısal ifade düşük kardinalite (kategorik) kabul edilebilir.
* **`KATEGORIK_ORAN_ESIGI` (0.05):** Benzersiz değer sayısının / toplam satır sayısına oranı %5'ten küçükse kategorik ihtimali çok yüksektir.

### 5. 🖥️ Kullanıcı Arayüzü (UI) ve Dosya Limitleri
* **`NULL_UYARI_ESIGI` (20.0):** Null (boş) veri oranı %20'yi geçerse arayüzde uyarı mahiyetli renk ataması yapılır.
* **`MAKS_DOSYA_BOYUTU_MB` (200):** Streamlit'e yüklenebilecek maksimum analiz dokümanı boyutu (200 MB).
* **Formatlar:** `csv`, `xlsx`, `xls`.