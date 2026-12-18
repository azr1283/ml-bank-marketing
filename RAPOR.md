# Veriden Karara: Üç Makine Öğrenmesi Modelinin Karşılaştırılması
**Banka telefon kampanyasında vadeli hesap açma tahmini (Bank Marketing)**

Makine Öğrenmesi Dersi · 2026–2027 Güz · Grup Projesi
Grup üyeleri: Azra Sağman, Yunus Emre Koçak, Eda Nur Çevik, Alperen Açıkgöz

---

## 1. Problem, veri kaynağı ve EDA *(Azra)*

Bir bankanın telefonla yaptığı pazarlama kampanyasında, müşterinin **vadeli mevduat hesabı açıp açmayacağını** tahmin eden ikili bir sınıflandırma problemi ele alındı. Amaç yalnızca yüksek doğruluk elde etmek değil; üç farklı algoritmayı aynı veri bölümleriyle, test verisini koruyarak ve sonuçları istatistiksel olarak yorumlayarak karşılaştırmaktır.

**Veri kaynağı.** UCI Machine Learning Repository'deki *Bank Marketing* veri seti (https://archive.ics.uci.edu/dataset/222/bank+marketing, lisans: CC BY 4.0; Moro, Cortez ve Rita, 2014). Veri, Portekiz'de bir bankanın gerçek telefon kampanyalarına aittir. Tam verinin (41.188 satır) rastgele seçilmiş **%10'luk örneği** (`bank-additional.csv`: **4.119 satır, 21 sütun**) kullanıldı. Özellikler: müşteri bilgileri (yaş, meslek, medeni durum, eğitim), banka bilgileri (kredi durumu), kampanya bilgileri (arama sayısı, ay, gün), önceki kampanya sonucu ve ekonomik göstergeler. Hedef sütun `y` (`yes`/`no`). Müşteri adı veya kimlik numarası yoktur.

**EDA.** 4.119 müşterinin 3.668'i `no` (%89,05), 451'i `yes` (%10,95): sınıflar **dengesizdir** (Şekil 1, sol). Eksik değer (NaN) ve tamamen aynı olan satır yoktur; ancak `unknown` değerleri eksik veri gibi davranır (`default` 803, `education` 167, `housing` ve `loan` 105'er, `job` 39, `marital` 11). `unknown` satırları silinmedi, ayrı bir kategori olarak tutuldu. Müşteri kimliği olmadığı için aynı müşterinin birden fazla kayıtta bulunup bulunmadığı kontrol edilemedi; bu bir sınırlılıktır. Yaş dağılımı `yes` ve `no` için benzerdir; yaş tek başına sınıfları ayıran güçlü bir özellik görünmemektedir (Şekil 1, sağ).

![Şekil 1. Sınıf dağılımı ve yaşa göre dağılım](rapor_gorseller/sekil1.png)

**Veri sızıntısı.** `duration` (son görüşmenin süresi) ancak arama bittikten sonra bilinir. Hesap açanların ortalama görüşme süresi 561 sn, açmayanlarınki 219 sn'dir (yaklaşık 2,6 kat); sütun sonucu önceden ele verdiği için **modelden çıkarıldı** (21 → 20 sütun).

**Veri setinin iki zorluğu:** (1) dengesiz sınıflar: Accuracy yanıltıcıdır, ana ölçüt Macro F1'dir; (2) 10 kategorik sütunun sayıya çevrilmesi, `unknown` değerleri ve `pdays` sütunundaki 999 özel kodu (daha önce aranmamış).

## 2. Yöntem

**2.1 Veri bölme ve ön işleme *(Yunus Emre)*.** Veri bir kez, sınıf oranlarını koruyarak (`stratify`, `random_state=42`) %70 / %15 / %15 ayrıldı. Tüm modeller aynı bölümleri kullandı; test verisi yalnızca en sonda ve bir kez kullanıldı.

| Bölüm | Örnek | no | yes |
|---|---|---|---|
| Train | 2.883 | 2.568 | 315 |
| Validation | 618 | 550 | 68 |
| Test | 618 | 550 | 68 |

Bütün ön işleme adımları `ColumnTransformer` + `Pipeline` içinde kuruldu; parametreler yalnızca eğitim kümesinde öğrenildi, validation ve test'e yalnızca `transform` uygulandı (veri sızıntısı önlendi). Sayısal sütunlarda medyanla doldurma (veride eksik olmasa da güvenlik için) ve KNN ile SVM için `StandardScaler`; kategorik sütunlarda en sık değerle doldurma ve `OneHotEncoder`. Karar ağacı ölçekten etkilenmediği için ölçeklenmedi.

**2.2 Üç baseline model *(Eda Nur)*.** Üç farklı algoritma varsayılan ayarlarla, aynı Train verisiyle eğitildi: (1) **KNN**: en yakın k komşunun oy çoğunluğu; (2) **SVM (rbf)**: iki sınıfı en geniş marjla ayıran sınır; (3) **Karar Ağacı**: evet/hayır sorularıyla dallanan kurallar. Validation sonuçları: KNN Accuracy 0,8964 / Macro F1 **0,6453**; SVM 0,8997 / **0,6126**; Karar Ağacı 0,8641 / **0,6438**. Accuracy %86–90 yüksek görünse de Macro F1 yalnızca 0,61–0,65'tir: Validation'da herkese "no" diyen bir model bile %89 Accuracy (Macro F1 ≈ 0,47) alırdı.

## 3. Hiperparametre seçimi ve çapraz doğrulama

**3.1 Validation ile ayar seçimi *(Alperen)*.** Ana ölçüt **Macro F1**. Her modelde üç ayar yalnızca Validation üzerinde denendi (varsayılan ayar listede):

| Model | Denenen ayar → Validation Macro F1 | Seçilen |
|---|---|---|
| KNN | k=3: 0,6513 · k=5: 0,6453 · k=9: 0,6316 | **k = 3** |
| SVM | C=0,1: 0,5003 · C=1: 0,6126 · C=10: 0,6664 | **C = 10** |
| Karar Ağacı | depth=3: 0,6549 · depth=5: 0,6280 · depth=None: 0,6438 | **depth = 3** |

SVM'de C = 0,1 iken model neredeyse herkese `no` diyor (Macro F1 ≈ 0,50); C büyüdükçe `yes` sınıfı daha çok tanındı. Karar ağacında derinliği 3'e sınırlamak ezberlemeyi azalttı. Farklar küçüktür ve Validation'da yalnızca 68 `yes` vardır; bu seçimlerde şansın payı olabilir. Validation'a göre en iyi iki model **SVM ve Karar Ağacı** olarak belirlendi ve McNemar için test sonuçları görülmeden sabitlendi.

**3.2 5-fold çapraz doğrulama *(Yunus Emre)*.** Seçilen ayarlarla yalnızca Train bölümünde `StratifiedKFold(5, shuffle=True, random_state=42)` uygulandı; test seti CV'ye katılmadı.

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Ort. ± std |
|---|---|---|---|---|---|---|
| KNN | 0,6157 | 0,6023 | 0,6277 | 0,5629 | 0,6591 | 0,6136 ± 0,0315 |
| SVM | 0,6229 | 0,6123 | 0,6525 | 0,6271 | 0,6505 | 0,6331 ± 0,0158 |
| Karar Ağacı | 0,5950 | 0,6127 | 0,6239 | 0,6324 | 0,6348 | 0,6198 ± 0,0146 |

SVM en yüksek ortalamaya ve düşük standart sapmaya sahip. KNN'nin standart sapması iki kat büyük, yani farklı veri bölümlerine daha duyarlı.

## 4. Test sonuçları ve istatistiksel karşılaştırma

**4.1 Nihai test değerlendirmesi *(Alperen)*.** Ayarlar kilitlendi; modeller **Train + Validation** birleşiminde baştan eğitildi ve Test'te **bir kez** değerlendirildi (618 örnek):

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| KNN (k=3) | 0,8803 | 0,6628 | 0,5912 | 0,6115 |
| SVM (C=10) | 0,8948 | 0,7317 | 0,6058 | **0,6364** |
| Karar Ağacı (depth=3) | **0,8997** | 0,8091 | 0,5699 | 0,5951 |

Sınıf bazlı sonuçlar: `yes` için KNN Precision 0,42 / Recall 0,22; SVM 0,55 / 0,24; Karar Ağacı 0,71 / 0,15. `no` için Recall 0,96–0,99.

![Şekil 2. Test setinde üç modelin Confusion Matrix'leri](rapor_gorseller/sekil2.png)

Accuracy ve Macro F1 farklı sıralama verdi: Karar Ağacı Accuracy'de birinci, Macro F1'de sonuncu. Çünkü `yes` dediğinde isabetli (Precision 0,71) ama `yes`'lerin yalnızca %15'ini yakalıyor (Şekil 2: 68 `yes`'ten 10'u doğru). Test'te herkese "no" diyen model %89,0 Accuracy alırdı; Karar Ağacı bunun yalnızca 1 puan üstünde, KNN ise altında. Bu, dengesiz veride Accuracy'nin yanıltıcı olduğunu gösteriyor. Üç modelde de en büyük hata, hesap açacak müşterilerin `no` sanılmasıdır.

**4.2 McNemar (exact) testi *(Eda Nur)*.** Validation'a göre seçilmiş SVM ve Karar Ağacı, aynı test örnekleri üzerinde karşılaştırıldı:

| | Ağaç doğru | Ağaç yanlış |
|---|---|---|
| **SVM doğru** | 542 | 11 (b) |
| **SVM yanlış** | 14 (c) | 51 |

**p = 0,69 (≥ 0,05):** doğruluk farkı gösterilemedi. Bu, modellerin eşit olduğunu kanıtlamaz; 618 örnekle fark kanıtlanamadı demektir. Fark yalnızca 25 örnekte var ve neredeyse eşit bölünmüş (Accuracy farkı 3 örnek). McNemar doğruluk farkına bakar, Macro F1'e değil; ikisi aynı ölçüt gibi yorumlanmamıştır. Test gücü, örnek sayısı (618) ve özellikle `yes` sayısı (68) ile sınırlıdır.

## 5. Yorum ve sonuç *(ortak)*

- **Validation:** SVM (C=10) 0,6664 ile birinci, Karar Ağacı 0,6549, KNN 0,6513. **Test Macro F1:** SVM 0,6364, KNN 0,6115, Karar Ağacı 0,5951.
- **Varsayılan ve optimize ayar:** en büyük iyileşme SVM'de (0,6126 → 0,6664); KNN ve Karar Ağacı'nda küçük.
- **CV ve Test farkı:** CV, Train'in farklı parçalarında hesaplanan ortalamadır; Test ise tek bir veri bölümü ve Train+Validation ile eğitilmiş modeldir. Üstelik Test'te yalnızca 68 `yes` vardır. CV ≈ 0,61–0,63, Test ≈ 0,60–0,64 çıkmıştır: yakın ama birebir aynı değil.
- **Yanlış tahmin örnekleri (SVM: 52 kaçırılan `yes`, 13 yanlış alarm):** (1) ilk kez aranmış, dikkat çeken özelliği olmayan 32 yaşında idari memur; model sıradan profili `no` sanmış olabilir. (2) Önceki kampanyası başarılı olan 45 yaşında yönetici, olumlu bir sinyale rağmen kaçırılmış (nedeni doğrulamadık). (3) Önceki kampanyası başarısız 66 yaşında emekli, yanlış alarm. Ortak neden, `yes` sınıfının az örnekle temsil edilmesi olabilir (hipotez).
- **Pratik sonuç:** üç model de hesap açacak müşterilerin dörtte üçünden fazlasını kaçırıyor; hiçbiri tek başına yeterli değil.

**Sınırlılıklar.** Test'te yalnızca 68 `yes` var; veri tek bir bankanın tek kampanyasından; tam verinin yalnızca %10'u kullanıldı; müşteri kimliği olmadığı için tekrarlı kayıtlar kontrol edilemedi; `pdays = 999` özel kod olduğu halde sayısal kullanıldı; `duration` çıkarıldığı için model yalnızca aramadan önce bilinenlerle çalışıyor; CV iç içe (nested) değil.

**Olası iyileştirme.** `class_weight="balanced"`, karar eşiğini düşürme, tam veri, `pdays=999` için ayrı özellik, Random Forest gibi topluluk modelleri.

## Kaynakça

1. Moro, S., Cortez, P. ve Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems. Veri: https://archive.ics.uci.edu/dataset/222/bank+marketing
2. scikit-learn belgeleri: https://scikit-learn.org/stable/
3. statsmodels, `mcnemar`: https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
4. Alpaydın, E. *Introduction to Machine Learning*, MIT Press; ders notları (Ünite 19: Deney Tasarımı ve Analizi).

## Grup içi iş bölümü (herkes 25 puanlık iş)

| Üye | Sorumlu olduğu bölümler | Puan |
|---|---|---|
| Azra Sağman | Veri seti ve problem tanımı, EDA (20) · README, rapor düzeni, requirements, teslim paketi (5) | 25 |
| Yunus Emre Koçak | Veri bölme ve ön işleme (15) · 5-fold CV (10) | 25 |
| Eda Nur Çevik | Üç baseline model (15) · McNemar testi (10) | 25 |
| Alperen Açıkgöz | Hiperparametre seçimi (15) · Test metrikleri ve Confusion Matrix (10) | 25 |

Hata analizi ve sonuç yorumları ortak yazılmıştır.
