# NumPy ile Sıfırdan MLP ve Pegasos SVM

İki sınıflandırma algoritmasının — **Multi-Layer Perceptron (MLP)** ve **Pegasos tabanlı SVM** — yalnızca Python + NumPy ile sıfırdan geliştirilmesi ve **HTRU2** (pulsar) ile **SMS Spam Collection** veri setleri üzerinde kapsamlı karşılaştırılması.

## Klasör yapısı

```
mlp_svm_from_scratch/
├── data/
│   └── raw/                 # HTRU_2.csv, SMSSpamCollection (pakete dahil edilmez)
├── src/
│   ├── __init__.py
│   ├── data_utils.py        # indirme, yükleme, bölme, ölçekleme, NumPy BoW & TF-IDF
│   ├── metrics.py           # metrikler, zamanlama, tablolar, grafikler
│   ├── mlp.py               # MLP: başlatma, aktivasyonlar, backprop, GD/Momentum/Adam, L2
│   ├── pegasos_svm.py       # Pegasos: alt-gradyan, η_t = 1/(λt), projeksiyon, mini-batch
│   └── experiments.py       # tüm deneyler → tablolar, grafikler, summary.md
├── results/
│   ├── figures/             # .png grafikler
│   ├── tables/              # .csv (tam) + .md (rapor) sonuç tabloları
│   ├── logs/                # eğitim geçmişleri (.json)
│   └── summary.md           # tüm sonuçları derleyen rapor taslağı (deneylerden sonra oluşur)
├── requirements.txt
└── README.md
```

## Kurulum ve çalıştırma

Tüm komutlar proje kök klasöründen çalıştırılır.

```bash
pip install -r requirements.txt
python -m src.data_utils --download      # 1) veri setlerini UCI'den indir + özet yazdır
python -m src.experiments --quick        # 2) ~1 dk'lık duman testi → results_quick/
python -m src.experiments                # 3) tüm deneyler → results/ (dizüstü bilgisayarda ~5-15 dk)
```

Diğer seçenekler:

```bash
python -m src.experiments --list                              # deney adları
python -m src.experiments --only mlp_optimizer peg_projection # yalnızca seçilen deneyler
python -m src.experiments --seed 7                            # farklı tohum
python -m src.experiments --only peg_lambda final --resume    # önceki koşunun üstüne devam et
```

`--resume`, aynı çıktı klasöründeki önceki koşunun sonuçlarını (`results/logs/_runner_state.json`) yükler. Böylece deneyler parça parça çalıştırılabilir; `final` yine tüm taramalardaki adaylar arasından seçim yapar ve `summary.md` her parçadan sonra güncellenir.

`--only` ile `final` tek başına çalıştırılırsa, tarama sonucu olmadığı için modeller temel ayarlarıyla karşılaştırılır.

İndirme çalışmazsa dosyaları elle `data/raw/` klasörüne koyun:

| Veri seti | Kaynak | Beklenen dosya |
|---|---|---|
| HTRU2 | https://archive.ics.uci.edu/dataset/372/htru2 | `HTRU_2.csv` |
| SMS Spam Collection | https://archive.ics.uci.edu/dataset/228/sms+spam+collection | `SMSSpamCollection` |

Kaggle kopyaları (`pulsar_stars.csv`, `spam.csv`) da otomatik tanınır.

## Deneyler

| Deney | İncelenen | Veri setleri |
|---|---|---|
| `mlp_init` | Random / Xavier / He × Sigmoid / ReLU (3 gizli katman, düz GD) | HTRU2, SMS-TFIDF |
| `mlp_activation` | Sigmoid, Tanh, ReLU, Leaky ReLU | HTRU2, SMS-TFIDF |
| `mlp_architecture` | 8, 32, 128, 32-16, 64-32-16 nöron | HTRU2, SMS-TFIDF |
| `mlp_learning_rate` | η ∈ {0.001, 0.01, 0.1, 1} (mini-batch GD) | HTRU2, SMS-TFIDF |
| `mlp_l2` | λ ∈ {0, 1e-5 … 1e-1} | HTRU2, SMS-TFIDF |
| `mlp_optimizer` | Batch GD, SGD, Mini-Batch GD, Momentum, Adam | HTRU2, SMS-TFIDF |
| `mlp_class_weight` | ağırlıksız vs dengeli sınıf ağırlığı (ek) | HTRU2, SMS-TFIDF |
| `peg_lambda` | λ ∈ {1e-6 … 1e-1} ve η_t = 1/(λt) | HTRU2, SMS-BoW, SMS-TFIDF |
| `peg_batch_size` | k ∈ {1, 4, 16, 64, 256} | 3 gösterim |
| `peg_iterations` | T ∈ {10² … 3·10⁵}, son iterasyon vs ortalama | 3 gösterim |
| `peg_epochs` | 1 … 50 epoch (k = 32, permütasyon) | 3 gösterim |
| `peg_lr_schedule` | 1/(λt) vs η₀/√t vs sabit η | 3 gösterim |
| `peg_projection` | projeksiyon açık/kapalı × λ, ‖w‖ seyri | 3 gösterim |
| `peg_class_weight` | ağırlıksız vs dengeli hinge (ek) | 3 gösterim |
| `sms_representation` | BoW vs TF-IDF, iki model | SMS-BoW, SMS-TFIDF |
| `final` | MLP vs Pegasos: doğrulama F1'ine göre seçim, 3 tohum ortalama ± std | 3 gösterim |

## Metodoloji

- **Bölme:** katmanlı (stratified) %70 eğitim / %10 doğrulama / %20 test, `random_state=42`.
- **Sızıntı önlemi:** ölçekleyici (μ, σ) ve vektörleştirici (sözlük, IDF) yalnızca eğitim bölümüne `fit` edilir.
- **Tek değişken ilkesi:** her taramada yalnızca incelenen hiperparametre değişir, diğerleri temel ayardadır (`experiments.py` → `MLP_BASELINE`, `PEG_BASELINE`).
- **Raporlama:** tablolardaki metrikler test bölümüne aittir; final seçim yalnızca doğrulama F1'ine göre yapılır.
- **Yakınsama:** MLP `J(W) = BCE + (λ/2)Σ‖W‖²`, Pegasos `f(w) = (λ/2)‖w‖² + hinge` ile izlenir.
- **Süre:** eğitim süresi saf optimizasyon süresidir; yakınsama grafiği için yapılan ölçümler dahil değildir.
- **Etiketler:** 1 = pozitif sınıf (Pulsar / Spam). Pegasos içeride `{-1, +1}` kullanır.
- **SMS ön işleme:** küçük harf → URL / e-posta / para birimi / telefon / sayı kalıpları sabit token'lara → noktalama temizliği → tokenization → `min_df=2`.
- **TF-IDF:** `idf = ln((1+n)/(1+df)) + 1`, satırlar L2 normalize. **PR-AUC:** Average Precision.

## Kütüphane kuralları

| Kütüphane | Kullanım |
|---|---|
| NumPy | MLP, Pegasos, ölçekleme, BoW, TF-IDF — **tüm matematik** |
| scikit-learn | **yalnızca** `train_test_split` ve `sklearn.metrics` |
| pandas | dosya okuma, sonuç tabloları |
| matplotlib | grafikler |

Keras, PyTorch, TensorFlow ve scikit-learn'ün model / vektörleştirici modülleri kullanılmaz.

## Kod içinden kullanım

```python
from src.data_utils import load_all_datasets
from src.mlp import MLP
from src.pegasos_svm import PegasosSVM
from src.metrics import evaluate_model, format_metrics

data = load_all_datasets()["HTRU2"]

mlp = MLP(hidden_layers=(16, 8), activation="relu", init="he", optimizer="adam",
          learning_rate=1e-3, batch_size=64, epochs=40, l2=1e-4, random_state=42)
mlp.fit(data.X_train, data.y_train, data.X_val, data.y_val)
print(format_metrics(evaluate_model(mlp, data.X_test, data.y_test, mlp.train_time_)[0], "MLP"))

svm = PegasosSVM(lam=1e-4, batch_size=1, epochs=10, projection=True, random_state=42)
svm.fit(data.X_train, data.y_train)
print(svm.summary())
```
