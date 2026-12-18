# Kod Açıklaması: Her Bölüm Ne Yapıyor, Neden Yapıyor?

Bu belge `ML_TermProject_Bank.ipynb` dosyasını sunum için bölüm bölüm açıklar. Her bölümde: **amaç**, **kod ne yapıyor**, **neden böyle**, **sunumda söylenecek cümle** ve **hocanın sorabileceği soru** var.

Kişi dağılımı (herkes 25 puan):

| Kişi | Bölümler |
|---|---|
| Azra | 0, 1, 2 (veri, EDA) + README ve teslim |
| Yunus Emre | 3, 4 (bölme, ön işleme), 7 (5-fold CV) |
| Eda Nur | 5 (baseline), 9 (McNemar) |
| Alperen | 6 (hiperparametre), 8 (test) |

---

## 0. Kütüphaneler *(Azra)*

**Amaç:** Kullanacağımız hazır araçları çağırmak.

| Kütüphane | Ne işe yarıyor? |
|---|---|
| `pandas` (`pd`) | Tablo (Excel gibi) işler. Veriyi okur, sütun seçer, sayar. |
| `numpy` (`np`) | Sayılarla hızlı işlem yapar. |
| `matplotlib` (`plt`), `seaborn` (`sns`) | Grafik çizer. |
| `scikit-learn` (`sklearn`) | Modelleri, bölme, ön işleme ve başarı ölçütlerini verir. |
| `statsmodels` | McNemar testini verir. |

`RS = 42` her yerde aynı rastgele sonucu almak içindir (tekrar üretilebilirlik).

**Sunumda:** "Kütüphaneler hazır araç kutusu. Veri için pandas, modeller için sklearn kullandık. Rastgele işlerde hep 42'yi kullandık ki sonuçlar her çalıştırmada aynı çıksın."

---

## 1. Veriyi açma *(Azra)*

**Kod ne yapıyor:** `pd.read_csv("veri/bank.csv", sep=";")` CSV dosyasını okuyup `df` adlı tabloya koyar. Sütunlar noktalı virgülle ayrıldığı için `sep=";"` yazılır. `df.shape` boyutu (4119, 21), `df.head()` ilk 5 satırı gösterir.

**Neden:** Veriyi görmeden hiçbir şey yapılamaz. İlk iş boyutuna ve içeriğine bakmak.

**Hoca sorarsa:** *"Neden sep=';'?"* → Dosyada sütunlar virgülle değil noktalı virgülle ayrılmış. Yazmazsak tüm tablo tek sütun olurdu.

---

## 2. EDA: veriyi tanıma *(Azra)*

**Amaç:** Modele geçmeden veriyi anlamak. Veriyi **değiştirmiyoruz**, sadece bakıyoruz.

| Kod | Ne gösterir? | Bulduğumuz |
|---|---|---|
| `df.dtypes` | Sütun tipleri | 10 sayısal, 10 kategorik özellik, hedef `y` |
| `df["y"].value_counts()` | Sınıf dağılımı | no 3.668 (%89), yes 451 (%11) |
| `df.isna().sum().sum()` | Boş (NaN) hücre toplamı | 0 |
| `df.duplicated().sum()` | Tamamen aynı satır | 0 |
| `(df == "unknown").sum()` | "unknown" sayısı | `default` 803, `education` 167, ... |
| `sns.countplot` | Sınıf grafiği | no, yes'in 8 katı |
| `sns.histplot` | Yaş dağılımı (renk yes/no) | İki grubun dağılımı benzer |

**Veri sızıntısı (duration):** `df.groupby("y")["duration"].mean()` yes için 561 sn, no için 219 sn gösterir. Görüşme süresini **arama bittikten sonra** biliriz; aramadan önce tahmin yapmak istiyorsak bu sütunu kullanamayız. `df.drop(columns="duration")` ile çıkarırız. Bu bir **veri sızıntısıdır** (sonucu önceden ele veren bilgi).

**İki zorluk:** (1) dengesiz sınıflar, (2) çok sayıda kategorik sütun ve `unknown` değerleri.

**Sunumda:** "Veride eksik ve tekrar eden satır yok ama sınıflar dengesiz: %89 no, %11 yes. Ayrıca duration sütunu sonucu önceden ele verdiği için çıkardık."

**Hoca sorarsa:**
- *"Veri sızıntısı nedir?"* → Modelin gerçek hayatta bilemeyeceği bir bilgiyi görmesi. Sınavda cevap anahtarını görmek gibi, skor yüksek çıkar ama gerçek başarı değildir.
- *"Unknown'ı neden silmediniz?"* → `default`'ta %19,5 unknown var, silsek verinin beşte birini kaybederdik. Ayrı bir kategori yaptık, ayrıca bu işlem veriden bir şey öğrenmeyi gerektirmediği için sızıntı yaratmaz.

---

## 3. Train / Validation / Test ayırma *(Yunus Emre)*

**Amaç:** Modeli **görmediği veriyle** sınamak.

| Parça | Oran | Ne için? |
|---|---|---|
| Train | %70 | Modeller buradan öğrenir |
| Validation | %15 | Ayarları seçmek için (deneme sınavı) |
| Test | %15 | Sadece en sonda, bir kez (final sınavı) |

**Kod ne yapıyor:**
1. `y = (df["y"] == "yes").astype(int)`: yes → 1, no → 0 (modeller sayı ister).
2. `X = df.drop(columns="y")`: özellikler (soru), `y` cevap.
3. İlk `train_test_split(..., test_size=0.15)`: %15'i test olarak ayırır, kalan %85 `dev`.
4. İkinci `train_test_split(..., test_size=0.15/0.85)`: kalanı train ve validation'a böler. `0.15/0.85` yazılır çünkü validation toplamın %15'i olmalı.
5. `stratify=y`: her parçada yes oranı %11 kalır.
6. `random_state=42`: bölme tekrar üretilebilir.

**Sonuç:** Train 2.883 (315 yes), Validation 618 (68 yes), Test 618 (68 yes).

**Sunumda:** "Veriyi bir kez böldük, test setini kilitledik. Test'e en sonda bir kez bakacağız ki sonuç tarafsız olsun."

**Hoca sorarsa:**
- *"Validation neden ayrı?"* → Ayar seçerken sonuçlara bakıyoruz. Bunu test'le yaparsak test tarafsız olmaz, final sorularına bakarak ders çalışmış oluruz.
- *"Stratify ne işe yarıyor?"* → Her parçada sınıf oranı aynı kalır. Yoksa şans eseri test'e hiç `yes` düşebilirdi.

---

## 4. Ön işleme (Pipeline) *(Yunus Emre)*

**Amaç:** Veriyi modelin anlayacağı hâle getirmek, **sızıntı olmadan**.

| Parça | Ne yapar? |
|---|---|
| `SimpleImputer(median)` | Sayısal sütunda boş varsa ortanca değeri koyar (bizde boş yok, güvenlik için) |
| `StandardScaler` | Sayıları aynı ölçeğe getirir (ortalama 0). Böylece büyük sayılı sütun (`nr.employed` binlerle) küçük sayılı olanı bastırmaz. **KNN ve SVM için gerekli.** |
| `SimpleImputer(most_frequent)` | Yazı sütunlarında boş varsa en sık değeri koyar |
| `OneHotEncoder` | Her yazıyı 0/1 sütunlarına çevirir (ör. meslek → `job_admin.`, `job_services`, ...). `unknown` da ayrı sütun olur. |
| `ColumnTransformer` | Sayısal sütunlara bir, yazı sütunlarına başka işlem uygular |
| `Pipeline` | Ön işleme + modeli tek pakette birleştirir |

**Kritik fikir:** `Pipeline` içinde `fit` sadece **eğitim verisinde** çalışır (medyan, ortalama gibi şeyler orada öğrenilir). Validation ve test'e sadece `transform` uygulanır. Böylece test'ten hiçbir bilgi sızmaz.

Karar ağacı ölçekten etkilenmediği için `olcekle=False`.

**Sunumda:** "Tüm ön işlemeyi Pipeline içine koyduk; böylece ortalama ve medyan gibi değerler sadece train'den öğreniliyor, test'ten bilgi sızmıyor."

**Hoca sorarsa:**
- *"Neden ölçekleme?"* → KNN mesafeye bakar. Ölçeksiz olsa binlerle değişen sütun mesafeyi ele geçirir.
- *"OneHot ne demek?"* → Model yazı anlamaz. "Meslek = idari memur" yerine her meslek için 0/1 sütunu yapıyoruz.

---

## 5. Üç baseline model *(Eda Nur)*

**Amaç:** Üç farklı algoritmayı ayar yapmadan (varsayılan) denemek.

| Model | Mantığı | Varsayılan |
|---|---|---|
| **KNN** | Yeni müşteriye en yakın k komşuya bakar, çoğunluk ne dediyse onu der | k = 5 |
| **SVM (rbf)** | İki sınıfı ayıran en geniş boşluklu sınırı arar, rbf eğri sınır çizebilir | C = 1 |
| **Karar Ağacı** | Evet/hayır soruları sorarak dallanır ("yaş > 30 mu?") | derinlik sınırsız |

`val_skor` fonksiyonu: modeli train ile eğitir (`fit`), validation için tahmin eder (`predict`), Accuracy ve Macro F1 döndürür.

**Sonuç (Validation Macro F1):** KNN 0,6453 · SVM 0,6126 · Karar Ağacı 0,6438.

**Önemli gözlem:** Accuracy %86–90 yüksek ama Macro F1 sadece 0,61–0,65. Çünkü sınıflar dengesiz: herkese "no" diyen model bile %89 Accuracy alır.

**Sunumda:** "Üç farklı yöntemi denedik. Accuracy yüksek görünse de Macro F1 düşük, çünkü sınıflar dengesiz ve modeller `yes` müşterileri zor buluyor."

**Hoca sorarsa:**
- *"Accuracy ile Macro F1 farkı?"* → Accuracy toplam doğru oranı, çoğunluk sınıfı baskın olur. Macro F1 her sınıfın F1'ini ayrı hesaplayıp ortalar, küçük sınıf da eşit önemde.
- *"Precision, recall, F1 ne?"* → Precision: "yes" dediklerimin kaçı gerçekten yes. Recall: gerçek yes'lerin kaçını buldum. F1: ikisinin dengeli ortalaması.

---

## 6. Hiperparametre seçimi *(Alperen)*

**Amaç:** Her modelin ayar düğmesini validation'da seçmek. **Test'e bakmıyoruz.**

| Model | Ayar | Denenen |
|---|---|---|
| KNN | `n_neighbors` (kaç komşu) | 3, 5, 9 |
| SVM | `C` (hata yapmama isteği) | 0,1, 1, 10 |
| Karar Ağacı | `max_depth` (en fazla derinlik) | 3, 5, sınırsız |

**Kod ne yapıyor:** Her ayarı sırayla dener, validation Macro F1'ini kaydeder, `np.argmax` ile en yükseği seçer. Sonra `sorted` ile en iyi **iki** modeli belirler (McNemar için, test'e bakmadan).

**Sonuç:** KNN k=3 (0,6513) · SVM C=10 (0,6664) · Ağaç depth=3 (0,6549). En iyi ikili: **SVM ve Karar Ağacı**.

**Dikkat çeken:** SVM'de C=0,1 iken Macro F1 0,50: model neredeyse herkese "no" diyor. Karar ağacı derinliği sınırlayınca (3) skor arttı: derin ağaç ezberliyor (overfitting).

**Sunumda:** "Her modelde 3 ayar denedik, Macro F1'e göre seçtik. Farklar küçük ve validation'da sadece 68 yes var, o yüzden seçimde şansın payı olabilir."

**Hoca sorarsa:**
- *"Hiperparametre nedir?"* → Modelin eğitimle öğrenilmeyen, bizim seçtiğimiz ayarı (KNN'de k gibi).
- *"Overfitting nedir?"* → Modelin eğitim verisini ezberleyip yeni veride kötü performans göstermesi.

---

## 7. 5-fold çapraz doğrulama *(Yunus Emre)*

**Amaç:** Modelin sadece tek bir bölmede değil, **farklı bölmelerde de tutarlı** olup olmadığına bakmak.

**Kod ne yapıyor:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` train'i 5 parçaya böler. `cross_val_score` her turda bir parçayı sınav, kalan 4'ünü eğitim yapar ve 5 Macro F1 puanı verir. **Sadece train kullanılır**, test'e dokunulmaz.

**Sonuç:** KNN 0,614 ± 0,032 · SVM **0,633 ± 0,016** · Ağaç 0,620 ± 0,015.

**Yorum:** SVM hem yüksek hem tutarlı (std küçük). KNN'nin std'si iki kat büyük: veri bölümüne daha duyarlı.

**Sunumda:** "Ortalamaya ve standart sapmaya baktık. SVM hem en yüksek hem en tutarlı."

**Hoca sorarsa:**
- *"CV sonucu ile test neden aynı değil?"* → Farklı örnekler ve farklı eğitim boyutu var. Test'te sadece 68 yes olduğu için birkaç müşteri bile skoru oynatır.
- *"Standart sapma ne diyor?"* → Beş puanın birbirinden ne kadar uzak olduğunu, yani modelin tutarlılığını.

---

## 8. Son eğitim ve test *(Alperen)*

**Amaç:** Tarafsız, nihai sonuç.

**Kod ne yapıyor:**
1. `pd.concat([X_train, X_val])`: train ve validation'ı birleştirir.
2. `clone(p).fit(...)`: ayarlar kilitli, modeli **baştan** birleşik veriyle eğitir (ön işleme de yeniden öğrenilir).
3. `predict(X_test)`: test'te **bir kez** tahmin yapar.
4. Accuracy, Macro Precision, Macro Recall, Macro F1 hesaplar; sınıf bazlı sonuçları da.
5. `confusion_matrix`: 4 kutu sayar (no'yu no bildi / no'yu yes sandı / yes'i no sandı / yes'i yes bildi).

**Sonuç:**

| Model | Accuracy | Macro F1 |
|---|---|---|
| KNN | 0,8803 | 0,6115 |
| SVM | 0,8948 | **0,6364** |
| Karar Ağacı | **0,8997** | 0,5951 |

**En önemli bulgu:** Karar Ağacı Accuracy'de birinci ama Macro F1'de sonuncu: yes dediğinde doğru ama yes'lerin sadece %15'ini buluyor (68'den 10). Accuracy bunu göstermiyor.

**Sunumda:** "Test'te herkese 'no' diyen model %89 alırdı. Karar ağacı bunun sadece 1 puan üstünde. Bu yüzden Macro F1'e bakıyoruz."

**Hoca sorarsa:** *"Neden Train+Validation ile yeniden eğittiniz?"* → Ayarlar belli olduktan sonra daha çok veriyle eğitmek modeli güçlendirir. Validation artık ayar seçmek için gerekli değil.

---

## 9. McNemar testi *(Eda Nur)*

**Amaç:** İki modelin farkı **gerçek mi, şans mı?**

**Kod ne yapıyor:** Validation'a göre seçilen iki modelin (SVM, Karar Ağacı) aynı test örneklerindeki doğru/yanlışlarına bakar:

| | Ağaç doğru | Ağaç yanlış |
|---|---|---|
| **SVM doğru** | 542 | 11 (b) |
| **SVM yanlış** | 14 (c) | 51 |

Sadece **b ve c**'ye bakılır (modellerin ayrıştığı örnekler). `mcnemar(..., exact=True)` p-değeri verir.

**Sonuç:** p = 0,69 ≥ 0,05 → fark gösterilemedi. Bu "eşittirler" demek değil, 618 örnekle fark kanıtlanamadı demek.

**Sunumda:** "Fark sadece 25 örnekte ve neredeyse eşit bölünmüş. McNemar doğruluk farkına bakıyor, Macro F1'e değil; ikisini karıştırmadık."

**Hoca sorarsa:**
- *"p değeri nedir?"* → Gerçekte fark yokken bu kadar farkı şans eseri görme olasılığı. 0,05'ten küçükse "fark var" için kanıt kabul ederiz.
- *"Neden ikiliyi test'e bakmadan seçtiniz?"* → Test'e bakıp seçseydik test tarafsız olmazdı.

---

## 10. Hata analizi *(ortak)*

**Kod ne yapıyor:** SVM'nin yanlış yaptığı müşterileri bulur (`np.where`): 52 kaçırılan yes, 13 yanlış alarm. 2 kaçırılan yes ve 1 yanlış alarm gösterir.

**Fikir:** Model neden yanıldı? Çoğu sıradan profil, `yes` az olduğu için model "no" demeyi tercih ediyor (hipotez).

---

## 11. Sonuç ve yorumlar *(ortak)*

Hocanın istediği 7 sorunun cevapları, sınırlılıklar ve iyileştirme önerileri (`class_weight`, karar eşiği, tam veri) notebook'un sonunda.

---

## Terimler sözlüğü

| Terim | Anlamı |
|---|---|
| **Overfitting** | Modelin eğitim verisini ezberlemesi |
| **Veri sızıntısı** | Gerçek hayatta bilinmeyen bilginin modele sızması |
| **Hiperparametre** | Bizim seçtiğimiz model ayarı (k, C, max_depth) |
| **Fold** | Çapraz doğrulamada verinin 5 parçasından biri |
| **Stratify** | Her parçada sınıf oranını korumak |
| **Macro F1** | Her sınıfın F1'inin düz ortalaması |
| **Confusion matrix** | Gerçek ve tahmini karşılaştıran 4 kutu |
| **p-değeri** | Farkın şans eseri çıkma olasılığı |
