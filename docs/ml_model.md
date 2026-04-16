# 🧠 ML Modeli Modülü (`ml_model.py`)

## 📌 Genel Bakış
Bu modül, veri tipi tahmin projesinin karar mekanizmasıdır. Yalnızca kurala veya makineye bağlı kalmak yerine **Hibrit (Hybrid)** bir yaklaşım sunar. Gelen veri öncelikle güçlü kural tabanlı (regex) bir filtreden geçirilir; eğer verinin yapısı bozuk veya tamamen belirsizse (kural eşiklerinin altında kalıyorsa) devreye makine öğrenmesi modelleri (Random Forest, Decision Tree, Gradient Boosting veya Voting Ensemble) girer.

## 🛠️ Kullanılan Teknolojiler
* **`pandas` & `numpy`**: Dinamik veri üretimi ve manipülasyon.
* **`scikit-learn` (`sklearn`)**: Sınıflandırma modelleri, Ensemble teknikleri (Voting Classifier) ve sistemin güvenilirliğini kanıtlayan K-Fold çapraz doğrulama.
* **`re` (Regex)**: 12 farklı tipin (Telefon, E-posta, URL vb.) kural tabanlı gelişmiş desen eşleştirmeleri.

---

## 🏗️ Sınıf Yapıları ve Çalışma Mantığı

### 1. `SentetikVeriUretici` (Eğitim Verisi Jeneratörü)
Çoğu sistem modelleri önceden eğitilmiş statik dosyalarla besler. Bu modül ise her başlatıldığında **sıfırdan sentetik kütüphaneler üreterek modelleri eğitir.**
* **12 Farklı Sınıf:** Sayısal (Integer), Sayısal (Float), Metin, Tarih, Kategorik, Boolean, Boş, E-posta, Telefon, URL, Para Birimi, ID/Kod.
* **Nasıl Çalışır?** Belirli oranlarda (random uniform) null değerler serpiştirir, bozma işlemleri yapar, uluslararası telefon numaraları formatları ve karışık e-posta adresleri oluşturur. Daha sonra bu dizileri vektörel çıkarım (`FeatureExtractor`) için hazırlar.

### 2. `HybridTahminSistemi` (Ana Karar Motoru)
Dış dünya ile (Streamlit arayüzü) iletişim kuran ana orkestratör sınıftır.
* İçerisinde **Random Forest**, **Decision Tree** ve **Gradient Boosting** algoritmalarını bulundurur. Ek olarak *Voting Ensemble* mimarisini destekler.

#### ⚙️ Temel Fonksiyonları:
* **`egit(self, n_per_class)`**: Üretilecek kolon sayısını alır. Sentetik jeneratörü ateşler ve RF, DT, GB ve Ensemble modellerini eğitir. Aynı esnada Çapraz Doğrulama skorlarını döndürür.
* **`_kural_tabanli_tahmin(self, kolon)`**: Olabilecek muhtemel tüm varyanslara (URL patterleri, +/- barındıran numaralar) karşı regex dener. Başarılıysa doğrudan sonucu (`%100` e yakın hızda) döndürür.
* **`tahmin_et(self, kolon, mod, ml_model)`**: Uygulamanın en merkezi kara deliğidir. Mod (`kural`, `ml`, `hybrid`) ve Algoritma (`rf`, `dt`, `gb`, `ens`) seçimine göre kolonları işler. Çok esnek bir karar yapısı sağlar.

---

## 🚀 Avantajları (v2 Yenilikleri)
1. Yeni sistemde (v2) 12 formata çıkartılmış desteklenen veri tipleri ile kurumsal ihtiyaçlar (URL, Para Birimi, Telefon) daha rahat tanımlanır.
2. `HistGradientBoostingClassifier` ve `VotingClassifier` aracılığıyla eskiden karar verilemeyen oldukça dağınık metinleri veya "ID/Kod" parçacıklarını algılayabilme yetisi maksimize edilmiştir.