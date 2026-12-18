# Veriden Karara: Üç Makine Öğrenmesi Modelinin Karşılaştırılması

Makine Öğrenmesi Dersi · 2026–2027 Güz · Grup Projesi
**Konu:** Banka telefon kampanyasında müşterinin vadeli hesap açıp açmayacağını tahmin etme (Bank Marketing)

## Grup üyeleri ve iş bölümü (herkes 25 puanlık iş)

| Üye | Sorumlu olduğu bölümler | Puan |
|---|---|---|
| Azra Sağman | 1–2: Veri seti, problem tanımı, EDA (20) · README, rapor düzeni, requirements, teslim paketi (5) | 25 |
| Yunus Emre Koçak | 3–4: Train/Val/Test ayırma, ön işleme (15) · 7: 5-fold CV (10) | 25 |
| Eda Nur Çevik | 5: Üç baseline model (15) · 9: McNemar testi (10) | 25 |
| Alperen Açıkgöz | 6: Hiperparametre seçimi (15) · 8: Test metrikleri ve Confusion Matrix (10) | 25 |

10–11 (hata analizi ve sonuç yorumları) ortak yazılmıştır. Rapordaki bölümler de aynı kişiler tarafından yazılmıştır (bkz. `RAPOR.pdf`).

## Veri seti

- Ad: **Bank Marketing** (`bank-additional.csv`, tam verinin %10'luk rastgele örneği: 4.119 satır, 21 sütun)
- Kaynak: UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/222/bank+marketing
- Lisans: CC BY 4.0
- Yazarlar: S. Moro, P. Cortez, P. Rita (2014), *A Data-Driven Approach to Predict the Success of Bank Telemarketing*, Decision Support Systems
- Hedef sütun: `y` (yes / no). Veri `veri/bank.csv` olarak pakettedir (ayırıcı: `;`).
- Veri sızıntısı nedeniyle `duration` sütunu çıkarılmıştır (açıklama notebook'ta).

## Çalıştırma adımları

1. Python 3.10 veya üstü kurulu olmalı (geliştirmede Python 3.15.2 kullanıldı).
2. Paketleri kurun:
   ```
   pip install -r requirements.txt
   ```
3. Bu klasörde Jupyter'i açıp `ML_TermProject_Bank.ipynb` dosyasını baştan sona çalıştırın (Kernel → Restart & Run All):
   ```
   jupyter notebook ML_TermProject_Bank.ipynb
   ```
   Google Colab'da çalıştırmak için `veri/bank.csv` dosyasını Colab'a yüklemeniz yeterlidir. Sonuçlar `random_state=42` ile tekrar üretilebilir. Çalışma süresi yaklaşık bir dakikadır.

## Kullanılan kütüphaneler

Python 3.15.2, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, statsmodels 0.15.0, matplotlib 3.11.2, seaborn 0.13.2

## Dosyalar

- `ML_TermProject_Bank.ipynb` — açıklamalı, çalıştırılmış ana notebook
- `RAPOR.pdf` — kısa rapor (4 sayfa); kaynağı `RAPOR.md`, grafikleri `rapor_gorseller/`
- `KOD_ACIKLAMASI.md` — her bölümün ne yaptığı, neden yapıldığı ve sunum notları
- `veri/bank.csv` — veri dosyası
- `requirements.txt`, `README.md`

## Yöntem özeti

70/15/15 stratified bölme → `ColumnTransformer` + `Pipeline` ile ön işleme (sayısal: medyan imputer + KNN/SVM için StandardScaler; kategorik: OneHotEncoder, `unknown` ayrı kategori) → KNN, SVM (rbf), Karar Ağacı → Validation'da hiperparametre seçimi (Macro F1) → Train üzerinde 5-fold StratifiedKFold CV → Train+Validation ile son eğitim → Test'te tek seferlik değerlendirme → Validation'a göre seçilmiş en iyi iki model için exact McNemar testi.

## Yapay zekâ kullanımı

Kodun hazırlanmasında ve kavramların öğrenilmesinde yapay zekâ aracı (Claude) kullanılmıştır. Grup üyeleri kendi bölümlerindeki kodu ve sonuçları açıklayabilir durumdadır.
