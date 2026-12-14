# -*- coding: utf-8 -*-
"""
metrics.py
==========

Değerlendirme katmanı. Bu modül şunları sağlar:

1. **Metrikler** — Accuracy, Precision, Recall, F1-Score, Confusion Matrix,
   ROC-AUC, PR-AUC (+ dengesiz veri için Specificity ve Balanced Accuracy).
2. **Zamanlama** — eğitim ve tahmin süresini ölçen ``Timer``.
3. **Model değerlendirme** — ``predict`` / ``decision_function`` arayüzüne sahip
   her modeli (MLP, Pegasos) tek çağrıda ölçen ``evaluate_model``.
4. **Tablolama** — deney sonuçlarını biriktirip CSV + Markdown olarak kaydeden
   ``ResultsLogger``.
5. **Grafikler** — confusion matrix, ROC ve PR eğrileri, yakınsama (amaç
   fonksiyonu) eğrileri, hiperparametre etkisi ve süre karşılaştırmaları.

Kütüphane kısıtları (şartname)
------------------------------
scikit-learn bu modülde YALNIZCA ``sklearn.metrics`` (başarım metrikleri) için
kullanılır. Grafikler matplotlib ile, tablolar pandas ile üretilir.

Etiket ve skor kuralları
------------------------
* ``y_true`` / ``y_pred`` ``{0, 1}`` veya ``{-1, +1}`` olabilir; içeride ``{0, 1}``'e
  çevrilir. **1 = pozitif sınıf** (Pulsar / Spam).
* ``y_score`` sürekli bir skordur ve pozitif sınıf için **büyük = daha olası**
  anlamı taşımalıdır. MLP için sigmoid çıkışı (olasılık), Pegasos için
  ``w·x + b`` karar değeri kullanılabilir. ROC-AUC ve PR-AUC eşikten bağımsızdır,
  yalnızca skorların sıralamasına bakar.

PR-AUC tanımı
-------------
PR-AUC olarak **Average Precision (AP)** raporlanır:
``AP = Σ_n (R_n − R_{n−1}) · P_n``. PR eğrisinin altındaki alanı trapez
kuralıyla hesaplamak iyimser sonuç verebildiği için AP tercih edilmiştir.
Rastgele bir sınıflandırıcının AP değeri pozitif sınıf oranına eşittir
(HTRU2 ≈ 0.09; SMS ≈ 0.13) — ROC-AUC'deki 0.5'in karşılığı budur.
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# scikit-learn'ün bu projede izin verilen ikinci kullanımı: başarım metrikleri.
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix as _sk_confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

__all__ = [
    "RESULTS_DIR", "FIGURES_DIR", "TABLES_DIR", "LOGS_DIR", "METRIC_COLUMNS", "CATEGORICAL_COLORS",
    "to_binary01", "Timer", "confusion_matrix_2x2", "compute_metrics", "evaluate_model",
    "format_metrics", "dataframe_to_markdown", "save_table", "ResultsLogger",
    "plot_confusion_matrix", "plot_confusion_matrices", "plot_roc_curves", "plot_pr_curves",
    "plot_convergence", "plot_metric_bars", "plot_hyperparam_effect", "plot_time_comparison",
    "style_axes", "add_legend", "save_figure", "series_styles",
]

PathLike = Union[str, Path]

# =============================================================================
# 1) Çıktı klasörleri
# =============================================================================

#: Proje kökü (bu dosya ``<kök>/src/metrics.py`` konumundadır).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"   # .png grafikler
TABLES_DIR: Path = RESULTS_DIR / "tables"     # .csv + .md tablolar
LOGS_DIR: Path = RESULTS_DIR / "logs"         # eğitim geçmişleri (loss/objective)

#: Sonuç tablolarında standart metrik sütun sırası.
METRIC_COLUMNS: List[str] = [
    "accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy",
    "roc_auc", "pr_auc", "tn", "fp", "fn", "tp", "train_time_s", "predict_time_s",
]


# =============================================================================
# 2) Etiket dönüşümü ve zamanlama
# =============================================================================

def to_binary01(y: Iterable) -> np.ndarray:
    """
    Etiketleri ``{0, 1}`` biçimine çevirir.

    Kabul edilen girişler: ``{0, 1}``, ``{-1, +1}``, ``{0}``, ``{1}``, ``{-1}`` ve
    bool diziler. Kural: ``y > 0 -> 1``, aksi halde ``0``.

    Hatalar
    -------
    ValueError : Bu kümelerin dışında bir değer varsa (örn. 2 veya 0.7).
    """
    arr = np.asarray(y).ravel()
    if arr.dtype == bool:
        return arr.astype(np.int64)
    values = set(np.unique(arr).tolist())
    if not (values <= {0, 1} or values <= {-1, 1}):
        raise ValueError(f"Etiketler {{0,1}} veya {{-1,+1}} olmalı; bulunan: {sorted(values)}")
    return (arr > 0).astype(np.int64)


class Timer:
    """
    Duvar saati süresini ölçen bağlam yöneticisi (``time.perf_counter`` tabanlı).

    Kullanım
    --------
    >>> with Timer() as t:
    ...     model.fit(X_train, y_train)
    >>> t.elapsed   # saniye
    """

    def __init__(self) -> None:
        self.elapsed: float = float("nan")
        self._start: Optional[float] = None

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info) -> bool:
        self.elapsed = time.perf_counter() - self._start
        return False  # istisnaları bastırma


# =============================================================================
# 3) Metrikler
# =============================================================================

def confusion_matrix_2x2(y_true: Iterable, y_pred: Iterable) -> np.ndarray:
    """
    İkili sınıflandırma için 2×2 karışıklık matrisi.

    Düzen (satır = gerçek sınıf, sütun = tahmin)::

                      Tahmin 0   Tahmin 1
        Gerçek 0   [[   TN    ,    FP   ],
        Gerçek 1    [   FN    ,    TP   ]]

    Tahminlerde tek sınıf olsa bile her zaman 2×2 döner (``labels=[0, 1]``).
    """
    return _sk_confusion_matrix(to_binary01(y_true), to_binary01(y_pred), labels=[0, 1])


def _safe_auc(func, y_true: np.ndarray, y_score: Optional[np.ndarray], name: str) -> float:
    """
    ROC-AUC / PR-AUC hesaplar; tanımsız durumlarda uyarı verip ``NaN`` döndürür.

    Tanımsız durumlar: skor verilmemesi, ``y_true``'da tek sınıf bulunması,
    skorlarda ``NaN``/``inf`` olması (örn. eğitimi ıraksamış model).
    """
    if y_score is None:
        return float("nan")
    score = np.asarray(y_score, dtype=np.float64).ravel()
    if score.shape[0] != y_true.shape[0]:
        raise ValueError("y_score ve y_true aynı uzunlukta olmalı.")
    if not np.all(np.isfinite(score)):
        warnings.warn(f"{name}: skorlarda NaN/inf var (model ıraksamış olabilir) -> NaN.", RuntimeWarning)
        return float("nan")
    if np.unique(y_true).size < 2:
        warnings.warn(f"{name}: y_true tek sınıf içeriyor, metrik tanımsız -> NaN.", RuntimeWarning)
        return float("nan")
    return float(func(y_true, score))


def compute_metrics(
    y_true: Iterable,
    y_pred: Iterable,
    y_score: Optional[Iterable] = None,
    train_time: Optional[float] = None,
    predict_time: Optional[float] = None,
) -> Dict[str, float]:
    """
    Şartnamedeki tüm metrikleri tek sözlükte hesaplar.

    Tanımlar (pozitif sınıf = 1)
    ----------------------------
    * Accuracy          = (TP + TN) / N
    * Precision         = TP / (TP + FP)       — "pozitif dediklerimin ne kadarı doğru?"
    * Recall (TPR)      = TP / (TP + FN)       — "gerçek pozitiflerin ne kadarını yakaladım?"
    * F1                = 2·P·R / (P + R)      — P ve R'nin harmonik ortalaması
    * Specificity (TNR) = TN / (TN + FP)
    * Balanced Accuracy = (Recall + Specificity) / 2
    * ROC-AUC           = ROC eğrisi (TPR–FPR) altındaki alan, eşikten bağımsız
    * PR-AUC            = Average Precision, eşikten bağımsız

    Dengesiz veride (HTRU2'de pulsar ≈ %9) "her şeye negatif de" diyen model
    %91 accuracy alır ama recall = 0'dır; bu yüzden Recall, F1 ve PR-AUC
    birlikte raporlanmalıdır.

    Parametreler
    ------------
    y_true : array-like — gerçek etiketler ({0,1} veya {-1,+1}).
    y_pred : array-like — tahmin edilen etiketler ({0,1} veya {-1,+1}).
    y_score : array-like | None
        Pozitif sınıf için sürekli skor (olasılık veya karar değeri).
        ``None`` ise ROC-AUC ve PR-AUC ``NaN`` olur.
    train_time : float | None — eğitim süresi (saniye).
    predict_time : float | None — tahmin süresi (saniye).

    Döndürür
    --------
    dict[str, float]
        Anahtarlar :data:`METRIC_COLUMNS` sırasıyla + ``n_samples``.
        Tanımsız oranlar (örn. hiç pozitif tahmin yoksa precision) 0 olarak raporlanır.
    """
    yt = to_binary01(y_true)
    yp = to_binary01(y_pred)
    if yt.shape != yp.shape:
        raise ValueError("y_true ve y_pred aynı uzunlukta olmalı.")

    tn, fp, fn, tp = confusion_matrix_2x2(yt, yp).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1": float(f1_score(yt, yp, zero_division=0)),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)) if np.unique(yt).size > 1 else float("nan"),
        "roc_auc": _safe_auc(roc_auc_score, yt, None if y_score is None else np.asarray(y_score), "ROC-AUC"),
        "pr_auc": _safe_auc(average_precision_score, yt, None if y_score is None else np.asarray(y_score), "PR-AUC"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "train_time_s": float(train_time) if train_time is not None else float("nan"),
        "predict_time_s": float(predict_time) if predict_time is not None else float("nan"),
        "n_samples": int(yt.shape[0]),
    }
    return metrics


def _model_scores(model, X: np.ndarray) -> Optional[np.ndarray]:
    """
    Modelden pozitif sınıf için sürekli skor alır.

    Öncelik: ``decision_function(X)`` → ``predict_proba(X)`` (2 sütunluysa ikinci sütun).
    İkisi de yoksa ``None``.
    """
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=np.float64).ravel()
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=np.float64)
        return proba[:, 1] if proba.ndim == 2 and proba.shape[1] == 2 else proba.ravel()
    return None


def evaluate_model(
    model,
    X: np.ndarray,
    y: Iterable,
    train_time: Optional[float] = None,
) -> Tuple[Dict[str, float], np.ndarray, Optional[np.ndarray]]:
    """
    Bir modeli verilen bölümde değerlendirir ve tahmin süresini ölçer.

    Beklenen model arayüzü (Adım 2'deki MLP ve Pegasos bu arayüzü uygular)
    ----------------------------------------------------------------------
    * ``predict(X) -> np.ndarray``           : sınıf etiketleri ({0,1} veya {-1,+1})
    * ``decision_function(X) -> np.ndarray`` : sürekli skor (veya ``predict_proba``)

    Tahmin süresi yalnızca ``predict`` çağrısını kapsar; skor hesabı ayrıca
    yapılır ve süreye dahil edilmez.

    Parametreler
    ------------
    model : object — eğitilmiş model.
    X : np.ndarray — özellikler.
    y : array-like — gerçek etiketler.
    train_time : float | None — eğitim süresi (tabloya eklenir).

    Döndürür
    --------
    metrics : dict[str, float] — :func:`compute_metrics` çıktısı.
    y_pred : np.ndarray        — {0,1} biçiminde tahminler.
    y_score : np.ndarray | None — sürekli skorlar (ROC/PR grafikleri için).
    """
    with Timer() as timer:
        y_pred = model.predict(X)
    y_score = _model_scores(model, X)
    metrics = compute_metrics(y, y_pred, y_score, train_time=train_time, predict_time=timer.elapsed)
    return metrics, to_binary01(y_pred), y_score


def format_metrics(metrics: Mapping[str, float], title: Optional[str] = None) -> str:
    """
    Metrik sözlüğünü okunaklı çok satırlı metne çevirir (konsol çıktısı için).

    Örnek çıktı::

        == MLP / HTRU2 ==
        Accuracy 0.9791 | Precision 0.9318 | Recall 0.8354 | F1 0.8810
        ROC-AUC 0.9720 | PR-AUC 0.9012 | Bal.Acc 0.9145
        CM [[TN 3221, FP 31], [FN 54, TP 274]]
        Eğitim 1.234 s | Tahmin 0.0021 s
    """
    def fmt(key: str) -> str:
        """Tek bir metriği 4 ondalıkla biçimler; eksik/NaN ise 'nan' yazar."""
        value = metrics.get(key, float("nan"))
        return "nan" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4f}"

    lines = []
    if title:
        lines.append(f"== {title} ==")
    lines.append(f"Accuracy {fmt('accuracy')} | Precision {fmt('precision')} | "
                 f"Recall {fmt('recall')} | F1 {fmt('f1')}")
    lines.append(f"ROC-AUC {fmt('roc_auc')} | PR-AUC {fmt('pr_auc')} | Bal.Acc {fmt('balanced_accuracy')}")
    if all(k in metrics for k in ("tn", "fp", "fn", "tp")):
        lines.append(f"CM [[TN {metrics['tn']}, FP {metrics['fp']}], [FN {metrics['fn']}, TP {metrics['tp']}]]")
    tt, pt = metrics.get("train_time_s", float("nan")), metrics.get("predict_time_s", float("nan"))
    lines.append(f"Eğitim {tt:.4g} s | Tahmin {pt:.4g} s")
    return "\n".join(lines)


# =============================================================================
# 4) Tablolama
# =============================================================================

def _default_formatter(column: str):
    """
    Sütun adına göre sayı biçimi seçer:
    süreler → 4 anlamlı basamak, metrikler → 4 ondalık,
    hiperparametreler (λ, öğrenme oranı …) → kısa genel biçim (``1e-05`` gibi küçük değerler kaybolmaz).
    """
    if column.endswith("_s") or column.endswith("_time"):
        return lambda v: f"{v:.4g}"
    if column in METRIC_COLUMNS:
        return lambda v: f"{v:.4f}"
    return lambda v: f"{v:g}"


def dataframe_to_markdown(
    df: pd.DataFrame,
    float_format: Optional[Union[str, Mapping[str, str]]] = None,
    index: bool = False,
) -> str:
    """
    DataFrame'i GitHub uyumlu Markdown tablosuna çevirir (``tabulate`` bağımlılığı olmadan).

    Parametreler
    ------------
    df : pd.DataFrame
    float_format : str | dict[str, str] | None
        Tümü için tek biçim (örn. ``"{:.3f}"``) ya da sütun bazlı sözlük.
        ``None`` ise süre sütunları ``{:.4g}``, diğer ondalıklılar ``{:.4f}``.
    index : bool, varsayılan False
        ``True`` ise indeks de ilk sütun olarak yazılır.
    """
    frame = df.reset_index() if index else df

    def cell(column: str, value) -> str:
        """Tek bir tablo hücresini metne çevirir (NaN → '–', '|' kaçışlanır)."""
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "–"
        if isinstance(value, (float, np.floating)):
            if isinstance(float_format, str):
                return float_format.format(value)
            if isinstance(float_format, Mapping) and column in float_format:
                return float_format[column].format(value)
            return _default_formatter(column)(value)
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(cell(c, v) for c, v in zip(frame.columns, row)) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator, *body])


def save_table(
    df: pd.DataFrame,
    stem: str,
    directory: Optional[PathLike] = None,
    float_format: Optional[Union[str, Mapping[str, str]]] = None,
) -> Tuple[Path, Path]:
    """
    Tabloyu hem CSV (tam hassasiyet, analiz için) hem Markdown (rapor için) olarak kaydeder.

    Parametreler
    ------------
    df : pd.DataFrame
    stem : str — uzantısız dosya adı, örn. ``"mlp_htru2_activation"``.
    directory : str | Path | None — varsayılan ``results/tables``.
    float_format : bkz. :func:`dataframe_to_markdown`.

    Döndürür
    --------
    (csv_path, md_path)
    """
    folder = Path(directory) if directory is not None else TABLES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = folder / f"{stem}.csv", folder / f"{stem}.md"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    md_path.write_text(dataframe_to_markdown(df, float_format) + "\n", encoding="utf-8")
    return csv_path, md_path


class ResultsLogger:
    """
    Deney sonuçlarını satır satır biriktiren ve tablo olarak kaydeden yardımcı.

    Her satır = deney parametreleri (model, veri seti, hiperparametreler) + metrikler.

    Kullanım
    --------
    >>> logger = ResultsLogger()
    >>> logger.log(metrics, model="MLP", dataset="HTRU2", activation="relu", lr=0.01)
    >>> df = logger.to_dataframe()
    >>> logger.save("mlp_activation")           # results/tables/mlp_activation.{csv,md}
    >>> logger.best(metric="f1", by="dataset")  # her veri setindeki en iyi satır
    """

    def __init__(self) -> None:
        self.rows: List[Dict] = []

    def log(self, metrics: Mapping[str, float], **params) -> None:
        """
        Bir sonuç satırı ekler.

        Parametreler
        ------------
        metrics : dict — :func:`compute_metrics` / :func:`evaluate_model` çıktısı.
        **params : deneyi tanımlayan alanlar (tablonun ilk sütunları olur).
        """
        self.rows.append({**params, **dict(metrics)})

    def __len__(self) -> int:
        return len(self.rows)

    def to_dataframe(self, metric_columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """
        Satırları DataFrame'e çevirir; parametre sütunları önce, metrikler
        :data:`METRIC_COLUMNS` sırasıyla sonra gelir.
        """
        df = pd.DataFrame(self.rows)
        if df.empty:
            return df
        metric_order = [c for c in (metric_columns or METRIC_COLUMNS + ["n_samples"]) if c in df.columns]
        param_cols = [c for c in df.columns if c not in metric_order]
        return df[param_cols + metric_order]

    def save(
        self,
        stem: str,
        directory: Optional[PathLike] = None,
        columns: Optional[Sequence[str]] = None,
        float_format: Optional[Union[str, Mapping[str, str]]] = None,
    ) -> Tuple[Path, Path]:
        """
        Tabloyu ``<directory>/<stem>.csv`` ve ``.md`` olarak kaydeder.

        ``columns`` verilirse Markdown/CSV yalnızca bu sütunları içerir
        (raporda daha kısa tablo istenirse).
        """
        df = self.to_dataframe()
        if columns is not None:
            df = df[[c for c in columns if c in df.columns]]
        return save_table(df, stem, directory, float_format)

    def best(self, metric: str = "f1", by: Optional[Union[str, Sequence[str]]] = None,
             maximize: bool = True) -> pd.DataFrame:
        """
        ``metric``'e göre en iyi satırı (``by`` verilirse her grup için) döndürür.

        Parametreler
        ------------
        metric : str — sıralama metriği (örn. ``"f1"``, ``"pr_auc"``).
        by : str | list[str] | None — gruplama sütun(lar)ı (örn. ``"dataset"``).
        maximize : bool — ``False`` ise en küçük değer (örn. süre) seçilir.
        """
        df = self.to_dataframe()
        if df.empty:
            return df
        ordered = df.sort_values(metric, ascending=not maximize, na_position="last")
        if by is None:
            return ordered.head(1).reset_index(drop=True)
        return ordered.groupby(by, sort=False, dropna=False).head(1).reset_index(drop=True)


# =============================================================================
# 5) Grafikler (matplotlib)
# =============================================================================
#
# Renk ve stil kuralları:
# * Kategorik seriler SABİT sırada renk alır (renkler sıraya göre döngüye girmez);
#   aynı model / ayar her grafikte aynı rengi alsın diye ``colors`` sözlüğü verilebilir.
#   Sıra, renk körlüğü simülasyonunda bitişik çiftlerin ayırt edilebilir kalacağı
#   şekilde seçilmiştir.
# * Sıralı (ordinal) hiperparametre taramaları (örn. λ = 1e-5 … 1e-1) için tek tonlu
#   açık→koyu mavi rampa kullanılabilir (``color_mode="sequential"``).
# * Izgara ve eksenler geri planda (açık gri), metinler nötr koyu gri; seri rengi
#   yalnızca çizgide/çubukta kullanılır.

#: Kategorik palet — sabit sıra (1: mavi, 2: turuncu, 3: su yeşili, 4: sarı,
#: 5: pembe, 6: yeşil, 7: mor, 8: kırmızı).
CATEGORICAL_COLORS: List[str] = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]
#: Tek tonlu mavi rampa (açık → koyu) — sıralı büyüklükler ve confusion matrix için.
_SEQUENTIAL_BLUE: List[str] = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]
_INK = "#191919"          # birincil metin
_INK_SECONDARY = "#666666"  # eksen etiketleri, lejant
_GRID = "#e7e7e7"         # ince ızgara
_AXIS = "#c2c2c2"         # eksen çizgisi
_REFERENCE = "#9c9c9c"    # referans çizgileri (rastgele sınıflandırıcı vb.)
_LINE_WIDTH = 2.0
_DPI = 150


def _series_styles(names: Sequence[str], colors: Optional[Mapping[str, str]] = None,
                   color_mode: str = "categorical") -> Dict[str, Dict[str, str]]:
    """
    Her seriye (renk, çizgi stili) atar.

    * ``colors`` sözlüğünde adı geçen seri o rengi alır (renk varlığı takip eder).
    * ``color_mode="categorical"``: kalan seriler sabit sırada palet renklerini alır.
      8'den fazla seri olursa yeni renk üretilmez; 9. seriden itibaren aynı sıra
      kesikli çizgiyle tekrar eder (renk + çizgi stili birlikte kimlik taşır).
    * ``color_mode="sequential"``: seriler verilen sırayla açık→koyu mavi tonlar alır
      (sıralı hiperparametre değerleri için; okunabilirlik için en açık tonlar atlanır).
    """
    styles: Dict[str, Dict[str, str]] = {}
    remaining = [n for n in names if not (colors and n in colors)]
    if color_mode == "sequential":
        ramp = _SEQUENTIAL_BLUE[3:]  # beyaz zeminde yeterli kontrast için açık uç kırpılır
        k = len(remaining)
        picks = [ramp[round(i * (len(ramp) - 1) / max(k - 1, 1))] for i in range(k)]
        for name, color in zip(remaining, picks):
            styles[name] = {"color": color, "linestyle": "-"}
    else:
        for i, name in enumerate(remaining):
            styles[name] = {
                "color": CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)],
                "linestyle": "-" if i < len(CATEGORICAL_COLORS) else "--",
            }
    if colors:
        for name in names:
            if name in colors:
                styles[name] = {"color": colors[name], "linestyle": "-"}
    return styles


def _style_axes(ax, grid_axis: str = "y") -> None:
    """Eksenleri sadeleştirir: üst/sağ çerçeve kapalı, ızgara açık gri ve arka planda."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
    ax.tick_params(colors=_INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(_INK_SECONDARY)
    ax.yaxis.label.set_color(_INK_SECONDARY)
    ax.title.set_color(_INK)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax, outside: bool = True, **kwargs) -> None:
    """
    Çerçevesiz, ikincil metin renginde lejant (yalnızca 2+ seri varsa).

    ``outside=True`` (varsayılan): lejant çizim alanının SAĞINA yerleştirilir;
    böylece hiçbir çizgi/çubuğun üstüne binmez (kayıtta ``bbox_inches="tight"``
    lejantı da kapsar).
    """
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) < 2:
        return
    if outside:
        kwargs = {"loc": "upper left", "bbox_to_anchor": (1.02, 1.0), "borderaxespad": 0.0, **kwargs}
    leg = ax.legend(frameon=False, fontsize=8.5, labelcolor=_INK_SECONDARY, **kwargs)
    leg.set_zorder(5)


def style_axes(ax, grid_axis: str = "y") -> None:
    """Özel grafiklerde projenin eksen stilini uygular (bkz. ``_style_axes``)."""
    _style_axes(ax, grid_axis)


def add_legend(ax, outside: bool = True, **kwargs) -> None:
    """Özel grafiklerde projenin lejant stilini uygular (bkz. ``_legend``)."""
    _legend(ax, outside=outside, **kwargs)


def series_styles(names: Sequence[str], colors: Optional[Mapping[str, str]] = None,
                  color_mode: str = "categorical") -> Dict[str, Dict[str, str]]:
    """Serilere sabit sırada renk/çizgi stili atar (bkz. ``_series_styles``)."""
    return _series_styles(names, colors, color_mode)


def save_figure(fig, save_path: PathLike):
    """Figürü projenin standart ayarlarıyla (150 dpi, sıkı kenar) kaydeder ve kapatır."""
    fig.tight_layout()
    return _finalize(fig, save_path, created=True)


def _get_ax(ax, figsize: Tuple[float, float]):
    """Eksen verilmemişse yeni figür oluşturur. Döndürür: (fig, ax, created)."""
    if ax is not None:
        return ax.figure, ax, False
    fig, new_ax = plt.subplots(figsize=figsize)
    return fig, new_ax, True


def _finalize(fig, save_path: Optional[PathLike], created: bool):
    """
    Figürü (istenirse) kaydeder.

    ``save_path`` verilmiş ve figür bu fonksiyonca oluşturulmuşsa, çok sayıda
    deney grafiği bellek tüketmesin diye figür kapatılır. Jupyter'de grafiği
    görmek için ``save_path`` vermeden çağırın.
    """
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=_DPI, bbox_inches="tight", facecolor="white")
        if created:
            plt.close(fig)
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str] = ("Negatif", "Pozitif"),
    title: str = "Karışıklık matrisi",
    normalize: bool = True,
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    2×2 karışıklık matrisini ısı haritası olarak çizer.

    Hücrelerde hem ham sayı hem satır yüzdesi yazar (örn. ``274\\n(%83.5)``).
    Satır yüzdesi = o gerçek sınıfın ne kadarının bu hücreye düştüğü; pozitif
    satırın sağ hücresi recall'a, negatif satırın sol hücresi specificity'ye eşittir.

    Parametreler
    ------------
    cm : np.ndarray, şekil (2, 2) — :func:`confusion_matrix_2x2` çıktısı.
    class_names : (negatif, pozitif) sınıf adları.
    title : str
    normalize : bool, varsayılan True
        ``True`` ise renk yoğunluğu satır oranına göre (dengesiz veride sayılar
        yerine oranlar karşılaştırılabilir), ``False`` ise ham sayıya göre.
    ax : matplotlib Axes | None
    save_path : str | Path | None — verilirse PNG olarak kaydedilir.
    """
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    ratios = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    shade = ratios if normalize else cm / max(cm.max(), 1)

    fig, ax, created = _get_ax(ax, (4.2, 3.8))
    cmap = LinearSegmentedColormap.from_list("seq_blue", _SEQUENTIAL_BLUE)
    ax.imshow(shade, cmap=cmap, vmin=0.0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            text_color = "#ffffff" if shade[i, j] > 0.55 else _INK
            ax.text(j, i, f"{cm[i, j]}\n(%{100 * ratios[i, j]:.1f})",
                    ha="center", va="center", color=text_color, fontsize=10)
    ax.set_xticks([0, 1], labels=[f"Tahmin: {c}" for c in class_names])
    ax.set_yticks([0, 1], labels=[f"Gerçek: {c}" for c in class_names])
    ax.set_title(title, fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=_INK_SECONDARY, labelsize=9, length=0)
    # Hücreler arasında 2 px beyaz boşluk.
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)


def plot_confusion_matrices(
    cms: Mapping[str, np.ndarray],
    class_names: Sequence[str] = ("Negatif", "Pozitif"),
    suptitle: Optional[str] = None,
    ncols: int = 3,
    normalize: bool = True,
    save_path: Optional[PathLike] = None,
):
    """
    Birden fazla karışıklık matrisini ızgara halinde yan yana çizer
    (örn. MLP vs Pegasos, ya da HTRU2 / SMS-BoW / SMS-TFIDF).

    Parametreler
    ------------
    cms : dict[str, np.ndarray] — başlık → 2×2 matris.
    ncols : int — satır başına grafik sayısı.
    Diğerleri: bkz. :func:`plot_confusion_matrix`.
    """
    names = list(cms)
    ncols = max(1, min(ncols, len(names)))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        plot_confusion_matrix(cms[name], class_names, title=name, normalize=normalize, ax=ax)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, color=_INK)
    fig.tight_layout()
    return _finalize(fig, save_path, created=True)


def plot_roc_curves(
    curves: Mapping[str, Tuple[Iterable, Iterable]],
    title: str = "ROC eğrileri",
    colors: Optional[Mapping[str, str]] = None,
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    Bir veya daha fazla modelin ROC eğrisini aynı eksende çizer.

    Lejantta her modelin ROC-AUC değeri yazılır. Kesikli köşegen = rastgele
    sınıflandırıcı (AUC = 0.5).

    Parametreler
    ------------
    curves : dict[str, (y_true, y_score)]
        Model adı → (gerçek etiketler, sürekli skorlar).
    title : str
    colors : dict[str, str] | None — modele sabit renk (grafikler arası tutarlılık için).
    ax, save_path : bkz. :func:`plot_confusion_matrix`.
    """
    fig, ax, created = _get_ax(ax, (5.2, 4.4))
    styles = _series_styles(list(curves), colors)
    ax.plot([0, 1], [0, 1], linestyle="--", color=_REFERENCE, linewidth=1, label="Rastgele (AUC = 0.50)")
    for name, (y_true, y_score) in curves.items():
        yt, ys = to_binary01(y_true), np.asarray(y_score, dtype=np.float64).ravel()
        if not np.all(np.isfinite(ys)):
            warnings.warn(f"ROC: '{name}' skorlarında NaN/inf var, çizilmedi.", RuntimeWarning)
            continue
        fpr, tpr, _ = roc_curve(yt, ys)
        auc = roc_auc_score(yt, ys)
        ax.plot(fpr, tpr, linewidth=_LINE_WIDTH, label=f"{name} (AUC = {auc:.3f})", **styles[name])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Yanlış pozitif oranı (FPR)")
    ax.set_ylabel("Doğru pozitif oranı (TPR / Recall)")
    ax.set_title(title, fontsize=11)
    _style_axes(ax, grid_axis="both")
    _legend(ax, outside=False, loc="lower right")  # ROC eğrileri sağ-alt köşeye nadiren uğrar
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)


def plot_pr_curves(
    curves: Mapping[str, Tuple[Iterable, Iterable]],
    title: str = "Precision-Recall eğrileri",
    colors: Optional[Mapping[str, str]] = None,
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    Bir veya daha fazla modelin Precision-Recall eğrisini aynı eksende çizer.

    Dengesiz veri setlerinde (HTRU2) ROC eğrisinden daha bilgilendiricidir.
    Lejantta her modelin PR-AUC (Average Precision) değeri yazılır. Yatay kesikli
    çizgi = pozitif sınıf oranı (rastgele sınıflandırıcının PR-AUC değeri).

    Parametreler
    ------------
    bkz. :func:`plot_roc_curves`.
    """
    fig, ax, created = _get_ax(ax, (6.6, 4.4))
    styles = _series_styles(list(curves), colors)
    baseline_drawn = False
    for name, (y_true, y_score) in curves.items():
        yt, ys = to_binary01(y_true), np.asarray(y_score, dtype=np.float64).ravel()
        if not baseline_drawn:
            prevalence = yt.mean()
            ax.axhline(prevalence, linestyle="--", color=_REFERENCE, linewidth=1,
                       label=f"Rastgele (AP = {prevalence:.2f})")
            baseline_drawn = True
        if not np.all(np.isfinite(ys)):
            warnings.warn(f"PR: '{name}' skorlarında NaN/inf var, çizilmedi.", RuntimeWarning)
            continue
        precision, recall, _ = precision_recall_curve(yt, ys)
        ap = average_precision_score(yt, ys)
        ax.step(recall, precision, where="post", linewidth=_LINE_WIDTH,
                label=f"{name} (AP = {ap:.3f})", **styles[name])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, fontsize=11)
    _style_axes(ax, grid_axis="both")
    _legend(ax)
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)


def plot_convergence(
    histories: Mapping[str, Iterable[float]],
    title: str = "Amaç fonksiyonunun eğitim boyunca değişimi",
    xlabel: str = "Epoch",
    ylabel: str = "Amaç fonksiyonu",
    logy: bool = False,
    logx: bool = False,
    color_mode: str = "categorical",
    colors: Optional[Mapping[str, str]] = None,
    x_values: Optional[Mapping[str, Iterable[float]]] = None,
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    Yakınsama grafiği: her modelin/ayarın amaç fonksiyonu değerlerini çizer.

    Şartname gereği her algoritma KENDİ amaç fonksiyonuyla izlenir:

    * MLP     : ``J(W) = (1/n) Σ BCE(y, ŷ) + (λ/2n) Σ ||W||²``  (L2'li çapraz entropi)
    * Pegasos : ``f(w) = (λ/2) ||w||² + (1/n) Σ max(0, 1 − y·w·x)``  (L2'li hinge)

    Bu iki büyüklük farklı ölçeklerde olduğundan aynı eksene çizilmemeli;
    her algoritma için ayrı grafik (veya ``ax`` ile yan yana alt grafikler) kullanın.

    Parametreler
    ------------
    histories : dict[str, Iterable[float]]
        Seri adı → amaç fonksiyonu değerleri (her epoch / değerlendirme noktası için bir değer).
    title, xlabel, ylabel : str
    logy : bool — y ekseni log ölçek (Pegasos'ta hızlı düşüş için faydalı). Pozitif olmayan
        değerler varsa otomatik olarak doğrusal ölçekte kalır.
    logx : bool — x ekseni log ölçek.
    color_mode : {"categorical", "sequential"}
        Kategorik ayarlar (aktivasyon, optimizer) için ``"categorical"``;
        sıralı değerler (λ, öğrenme oranı, batch boyutu) için ``"sequential"``.
    colors : dict[str, str] | None — seriye sabit renk.
    x_values : dict[str, Iterable[float]] | None
        Seri bazında x değerleri (örn. Pegasos'ta iterasyon numaraları). Verilmezse 1, 2, … n.
    ax, save_path : bkz. :func:`plot_confusion_matrix`.
    """
    fig, ax, created = _get_ax(ax, (6.0, 4.0))
    styles = _series_styles(list(histories), colors, color_mode)
    all_positive = True
    for name, values in histories.items():
        y = np.asarray(list(values), dtype=np.float64)
        x = (np.asarray(list(x_values[name]), dtype=np.float64)
             if x_values is not None and name in x_values else np.arange(1, len(y) + 1))
        finite = np.isfinite(y)
        all_positive &= bool(np.all(y[finite] > 0))
        ax.plot(x[finite], y[finite], linewidth=_LINE_WIDTH, label=name, **styles[name])
    if logy and all_positive:
        ax.set_yscale("log")
    elif logy:
        warnings.warn("logy istendi ama pozitif olmayan değerler var; doğrusal ölçek kullanıldı.")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    _style_axes(ax, grid_axis="y")
    _legend(ax)
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)


def plot_metric_bars(
    df: pd.DataFrame,
    category_col: str,
    metrics: Sequence[str] = ("f1", "roc_auc", "pr_auc"),
    title: str = "Metrik karşılaştırması",
    ylim: Optional[Tuple[float, float]] = (0.0, 1.0),
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    Kategorik bir hiperparametrenin (aktivasyon, başlatma, optimizer, BoW/TF-IDF …)
    metriklere etkisini gruplanmış çubuk grafikle gösterir.

    x ekseni = ``category_col`` değerleri; her grupta ``metrics`` başına bir çubuk.

    Parametreler
    ------------
    df : pd.DataFrame — ``category_col`` ve ``metrics`` sütunlarını içermeli
         (her kategori için tek satır; birden fazlaysa ortalaması alınır).
    category_col : str
    metrics : Sequence[str]
    title : str
    ylim : (alt, üst) | None
    ax, save_path : bkz. :func:`plot_confusion_matrix`.
    """
    metric_labels = {
        "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
        "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "balanced_accuracy": "Bal. Accuracy",
        "specificity": "Specificity",
    }
    table = df.groupby(category_col, sort=False)[list(metrics)].mean()
    categories = [str(c) for c in table.index]
    n_cat, n_met = len(categories), len(metrics)

    fig, ax, created = _get_ax(ax, (max(5.0, 1.5 + 0.35 * n_cat * n_met), 4.0))
    group_width = 0.8
    bar_width = group_width / n_met
    x = np.arange(n_cat)
    styles = _series_styles(list(metrics))
    for k, metric in enumerate(metrics):
        offsets = x - group_width / 2 + (k + 0.5) * bar_width
        ax.bar(offsets, table[metric].to_numpy(), width=bar_width, color=styles[metric]["color"],
               edgecolor="white", linewidth=1.0,  # komşu çubuklar arasında ince boşluk
               label=metric_labels.get(metric, metric))
    ax.set_xticks(x, labels=categories)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel(category_col)
    ax.set_ylabel("Skor")
    ax.set_title(title, fontsize=11)
    _style_axes(ax, grid_axis="y")
    _legend(ax)
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)


def plot_hyperparam_effect(
    df: pd.DataFrame,
    param_col: str,
    metric: str = "f1",
    group_col: Optional[str] = None,
    logx: bool = False,
    logy: bool = False,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    colors: Optional[Mapping[str, str]] = None,
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    Sayısal bir hiperparametrenin (λ, öğrenme oranı, batch boyutu, epoch …)
    bir metriğe etkisini çizgi + nokta grafikle gösterir.

    Parametreler
    ------------
    df : pd.DataFrame — ``param_col`` ve ``metric`` sütunlarını içermeli.
    param_col : str — x ekseni (sayısal).
    metric : str — y ekseni (örn. ``"f1"``, ``"pr_auc"``, ``"train_time_s"``).
    group_col : str | None — verilirse her grup ayrı çizgi olur (örn. ``"dataset"``, ``"model"``).
    logx : bool — λ ve öğrenme oranı taramaları için ``True`` önerilir.
    logy : bool — y ekseni log ölçek (amaç fonksiyonu, süre gibi büyüklük farkı çok olan değerler).
    title, xlabel, ylabel : str | None — eksen/başlık metinleri (varsayılan: sütun adları).
    colors : dict[str, str] | None — gruba sabit renk.
    ax, save_path : bkz. :func:`plot_confusion_matrix`.
    """
    fig, ax, created = _get_ax(ax, (6.0, 4.0))
    groups = [(None, df)] if group_col is None else list(df.groupby(group_col, sort=False))
    names = ["_tek_"] if group_col is None else [str(g) for g, _ in groups]
    styles = _series_styles(names, colors)
    for (group, frame), name in zip(groups, names):
        agg = frame.groupby(param_col)[metric].mean().sort_index()
        ax.plot(agg.index.to_numpy(dtype=float), agg.to_numpy(), marker="o", markersize=5,
                linewidth=_LINE_WIDTH, label=None if group_col is None else name, **styles[name])
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel or param_col)
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or f"{param_col} değerine göre {metric}", fontsize=11)
    _style_axes(ax, grid_axis="y")
    _legend(ax)
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)


def _format_seconds(value: float) -> str:
    """Süreyi okunaklı birimle yazar: 2.31 s, 45.2 ms, 380 µs."""
    if value >= 1.0:
        return f"{value:.2f} s"
    if value >= 1e-3:
        return f"{value * 1e3:.1f} ms"
    return f"{value * 1e6:.0f} µs"


def plot_time_comparison(
    df: pd.DataFrame,
    label_col: str,
    time_cols: Sequence[str] = ("train_time_s", "predict_time_s"),
    title: str = "Eğitim ve tahmin süreleri",
    logx: bool = True,
    annotate: bool = True,
    ax=None,
    save_path: Optional[PathLike] = None,
):
    """
    Modellerin eğitim ve tahmin sürelerini yatay **nokta grafiği** ile karşılaştırır.

    Eğitim ve tahmin süreleri arasında genellikle birkaç büyüklük mertebesi fark
    olduğundan log ölçek gerekir; log ölçekte çubuk uzunluğu anlamsız olduğu için
    çubuk yerine nokta kullanılır. Her satır bir model/deney, her renk bir süre türüdür.

    Parametreler
    ------------
    df : pd.DataFrame — ``label_col`` ve ``time_cols`` sütunlarını içermeli
         (aynı etiketten birden fazla satır varsa ortalaması alınır).
    label_col : str — satır etiketi (örn. ``"model"`` veya ``"deney"``).
    time_cols : Sequence[str] — çizilecek süre sütunları (saniye).
    title : str
    logx : bool, varsayılan True
    annotate : bool, varsayılan True — her noktanın yanına süre değerini yazar.
    ax, save_path : bkz. :func:`plot_confusion_matrix`.
    """
    names = {"train_time_s": "Eğitim süresi", "predict_time_s": "Tahmin süresi"}
    table = df.groupby(label_col, sort=False)[list(time_cols)].mean()
    categories = [str(c) for c in table.index]
    fig, ax, created = _get_ax(ax, (6.0, max(2.4, 0.55 * len(categories) + 1.4)))
    y = np.arange(len(categories))[::-1]  # ilk satır üstte
    styles = _series_styles(list(time_cols))
    for col in time_cols:
        values = table[col].to_numpy(dtype=float)
        ax.scatter(values, y, s=64, color=styles[col]["color"], edgecolor="white", linewidth=1.5,
                   zorder=3, label=names.get(col, col))
        if annotate:
            for v, yy in zip(values, y):
                if np.isfinite(v):
                    ax.annotate(_format_seconds(v), (v, yy), xytext=(7, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=8, color=_INK_SECONDARY)
    if logx:
        ax.set_xscale("log")
    ax.margins(x=0.12)  # sağdaki değer etiketlerine yer
    ax.set_yticks(y, labels=categories)
    ax.set_ylim(-0.7, len(categories) - 0.3)
    ax.set_xlabel("Süre (saniye" + (", log ölçek)" if logx else ")"))
    ax.set_title(title, fontsize=11)
    _style_axes(ax, grid_axis="x")
    _legend(ax)
    if created:
        fig.tight_layout()
    return _finalize(fig, save_path, created)
