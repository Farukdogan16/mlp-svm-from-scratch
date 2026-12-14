# -*- coding: utf-8 -*-
"""
data_utils.py
=============

Projenin veri katmanı. Bu modül şunları yapar:

1. HTRU2 ve SMS Spam Collection veri setlerini UCI deposundan indirir (isteğe bağlı).
2. Ham dosyaları okuyup etiketleri ``{0, 1}`` biçimine getirir.
3. Veriyi katmanlı (stratified) olarak eğitim / doğrulama / test bölümlerine ayırır.
4. Sayısal özellikleri NumPy ile z-skor standartlaştırmasından geçirir.
5. SMS metinlerini sıfırdan yazılmış NumPy vektörleştiricilerle
   **Bag of Words (BoW)** ve **TF-IDF** matrislerine dönüştürür.

Kütüphane kısıtları (şartname)
------------------------------
* Ölçekleme, metin temizleme, tokenization, BoW ve TF-IDF tamamen saf Python + NumPy.
* scikit-learn bu modülde YALNIZCA ``train_test_split`` için kullanılır.
* pandas yalnızca dosya okuma ve özet tablo üretimi için kullanılır.

Etiket kuralı
-------------
Bütün yükleyiciler etiketleri ``{0, 1}`` döndürür; **1 = pozitif (ilgilenilen) sınıf**:

* HTRU2 : 1 = Pulsar, 0 = Pulsar değil (RFI / gürültü)
* SMS   : 1 = Spam,   0 = Ham (normal mesaj)

Pegasos SVM ``{-1, +1}`` etiketleriyle çalışır; dönüşüm için :func:`to_svm_labels`.

Veri sızıntısı (data leakage) önlemi
------------------------------------
Ölçekleyici (μ, σ) ve vektörleştirici (sözlük, IDF) **yalnızca eğitim bölümüne**
``fit`` edilir; doğrulama ve test bölümlerine aynı parametrelerle ``transform``
uygulanır. Böylece test verisi hakkında hiçbir bilgi eğitime sızmaz.

Hızlı kullanım
--------------
Proje kök klasöründen::

    python -m src.data_utils --download     # veri setlerini indir + özetini yazdır

Kod içinden::

    from src.data_utils import prepare_htru2, prepare_sms
    htru = prepare_htru2()                        # standartlaştırılmış HTRU2
    sms_bow = prepare_sms(representation="bow")   # SMS -> BoW
    sms_tfidf = prepare_sms(representation="tfidf")
    print(htru.summary())
"""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

# scikit-learn'ün bu projede izin verilen iki kullanımından biri: eğitim/test bölmesi.
from sklearn.model_selection import train_test_split

__all__ = [
    # sabitler
    "PROJECT_ROOT", "DATA_DIR", "HTRU2_FEATURE_NAMES", "HTRU2_CLASS_NAMES", "SMS_CLASS_NAMES",
    "ENGLISH_STOPWORDS",
    # indirme / yükleme
    "download_datasets", "load_htru2", "load_sms",
    # bölme / etiket / batch yardımcıları
    "split_indices", "to_svm_labels", "to_binary_labels", "compute_class_weights",
    "iterate_minibatches",
    # dönüştürücüler
    "StandardScaler", "TextPreprocessor", "BagOfWordsVectorizer", "TfidfVectorizer",
    # yüksek seviyeli hazırlayıcılar
    "DatasetSplits", "prepare_htru2", "prepare_sms", "prepare_sms_representations",
    "load_all_datasets",
]

PathLike = Union[str, Path]

# =============================================================================
# 1) Yol ve kaynak sabitleri
# =============================================================================

#: Proje kök klasörü (bu dosya ``<kök>/src/data_utils.py`` konumundadır).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

#: Ham veri dosyalarının beklendiği klasör. Şartname gereği bu klasördeki veri
#: dosyaları paket çıktısına dahil edilmez (bkz. ``.gitignore``).
DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"

#: Aranacak dosya adları (öncelik sırasıyla). Kaggle kopyaları da desteklenir.
HTRU2_FILENAMES: Tuple[str, ...] = ("HTRU_2.csv", "pulsar_stars.csv")
SMS_FILENAMES: Tuple[str, ...] = (
    "SMSSpamCollection", "SMSSpamCollection.txt", "SMSSpamCollection.tsv", "spam.csv",
)

#: Resmî UCI indirme adresleri ve zip içindeki hedef dosya adları.
UCI_SOURCES: Dict[str, Dict[str, str]] = {
    "htru2": {
        "url": "https://archive.ics.uci.edu/static/public/372/htru2.zip",
        "page": "https://archive.ics.uci.edu/dataset/372/htru2",
        "member": "HTRU_2.csv",
    },
    "sms": {
        "url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "page": "https://archive.ics.uci.edu/dataset/228/sms+spam+collection",
        "member": "SMSSpamCollection",
    },
}

#: HTRU2 özellik adları — veri setinin Readme dosyasındaki sütun sırası.
#: (İlk 4'ü "entegre puls profili", son 4'ü "DM-SNR eğrisi" istatistikleri.)
#: Not: UCI web sayfasındaki değişken tablosu basıklık/çarpıklık sırasını ters
#: listeler; CSV dosyasının kendisi Readme sırasını izler.
HTRU2_FEATURE_NAMES: List[str] = [
    "profile_mean", "profile_std", "profile_excess_kurtosis", "profile_skewness",
    "dmsnr_mean", "dmsnr_std", "dmsnr_excess_kurtosis", "dmsnr_skewness",
]

#: Sınıf adları (indeks 0 = negatif, indeks 1 = pozitif).
HTRU2_CLASS_NAMES: Tuple[str, str] = ("Pulsar değil", "Pulsar")
SMS_CLASS_NAMES: Tuple[str, str] = ("Ham", "Spam")


# =============================================================================
# 2) İndirme
# =============================================================================

def download_datasets(
    data_dir: Optional[PathLike] = None,
    force: bool = False,
    timeout: int = 60,
) -> Dict[str, Path]:
    """
    HTRU2 ve SMS Spam Collection veri setlerini UCI deposundan indirip açar.

    Parametreler
    ------------
    data_dir : str | Path | None
        Dosyaların kaydedileceği klasör. ``None`` ise ``<proje>/data/raw``.
    force : bool, varsayılan False
        ``True`` ise dosya zaten mevcut olsa bile yeniden indirilir.
    timeout : int, varsayılan 60
        HTTP isteği için saniye cinsinden zaman aşımı.

    Döndürür
    --------
    dict[str, Path]
        Başarıyla hazırlanan dosyalar: ``{"htru2": <yol>, "sms": <yol>}``.

    Notlar
    ------
    İnternet erişimi yoksa veya indirme başarısız olursa hata fırlatmaz;
    ekrana elle indirme talimatı yazar ve başarılı olanları döndürür.
    """
    target_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    ready: Dict[str, Path] = {}

    for key, src in UCI_SOURCES.items():
        target = target_dir / src["member"]
        if target.exists() and not force:
            print(f"[{key}] zaten mevcut: {target}")
            ready[key] = target
            continue
        try:
            print(f"[{key}] indiriliyor: {src['url']}")
            request = urllib.request.Request(src["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            if not _extract_member_from_zip(payload, src["member"], target):
                raise RuntimeError(f"zip içinde '{src['member']}' bulunamadı")
            print(f"[{key}] hazır: {target}")
            ready[key] = target
        except Exception as exc:  # ağ hatası, bozuk zip vb.
            print(
                f"[{key}] indirilemedi ({exc}).\n"
                f"    Elle indirme: {src['page']} sayfasından zip dosyasını indirin ve içindeki\n"
                f"    '{src['member']}' dosyasını şu klasöre koyun: {target_dir}"
            )
    return ready


def _extract_member_from_zip(payload: bytes, member_name: str, target: Path, _depth: int = 0) -> bool:
    """
    Zip arşivinden (gerekirse iç içe zip'lerden) adı ``member_name`` olan dosyayı
    ``target`` yoluna yazar.

    Güvenlik notu: Çıktı yolu zip içindeki dosya adından değil, sabit ``target``
    parametresinden gelir; bu yüzden "zip slip" (../ ile dışarı yazma) riski yoktur.

    Döndürür
    --------
    bool : Dosya bulunup yazıldıysa ``True``.
    """
    if _depth > 2:  # aşırı iç içe arşivlere karşı sınır
        return False
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        for info in members:
            if Path(info.filename).name.lower() == member_name.lower():
                target.write_bytes(archive.read(info))
                return True
        for info in members:
            if info.filename.lower().endswith(".zip"):
                if _extract_member_from_zip(archive.read(info), member_name, target, _depth + 1):
                    return True
    return False


def _find_data_file(data_dir: Optional[PathLike], candidates: Sequence[str], dataset_key: str) -> Path:
    """
    ``candidates`` listesindeki ilk mevcut dosyanın yolunu döndürür.

    Bulunamazsa, kullanıcıya ne yapması gerektiğini söyleyen açıklayıcı bir
    ``FileNotFoundError`` fırlatır.
    """
    folder = Path(data_dir) if data_dir is not None else DATA_DIR
    for name in candidates:
        path = folder / name
        if path.is_file():
            return path
    src = UCI_SOURCES[dataset_key]
    raise FileNotFoundError(
        f"'{dataset_key}' veri dosyası bulunamadı.\n"
        f"  Aranan klasör : {folder}\n"
        f"  Aranan adlar  : {', '.join(candidates)}\n"
        f"  Çözüm         : proje kökünde `python -m src.data_utils --download` çalıştırın\n"
        f"                  ya da {src['page']} adresinden indirip '{src['member']}'\n"
        f"                  dosyasını bu klasöre koyun."
    )


# =============================================================================
# 3) Ham veri yükleyiciler
# =============================================================================

def load_htru2(data_dir: Optional[PathLike] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    HTRU2 (Pulsar Star) veri setini okur.

    Parametreler
    ------------
    data_dir : str | Path | None
        ``HTRU_2.csv`` (UCI, başlıksız) veya ``pulsar_stars.csv`` (Kaggle, başlıklı)
        dosyasını içeren klasör. ``None`` ise ``<proje>/data/raw``.

    Döndürür
    --------
    X : np.ndarray, şekil (17898, 8), float64
        Entegre puls profili ve DM-SNR eğrisinin ortalama, standart sapma,
        fazla basıklık (excess kurtosis) ve çarpıklık (skewness) değerleri.
    y : np.ndarray, şekil (17898,), int64
        1 = Pulsar (1.639 örnek, ≈%9,2), 0 = Pulsar değil (16.259 örnek).
    feature_names : list[str]
        :data:`HTRU2_FEATURE_NAMES`.

    Hatalar
    -------
    FileNotFoundError : Dosya yoksa (indirme talimatıyla birlikte).
    ValueError        : Sütun sayısı 9 değilse veya sayısal olmayan / eksik değer varsa.
    """
    path = _find_data_file(data_dir, HTRU2_FILENAMES, "htru2")
    raw = pd.read_csv(path, header=None)
    numeric = raw.apply(pd.to_numeric, errors="coerce")

    # Kaggle sürümünde ilk satır başlıktır -> sayıya dönüşmez -> o satırı at.
    if numeric.iloc[0].isna().any():
        numeric = numeric.iloc[1:].reset_index(drop=True)
    if numeric.shape[1] != 9:
        raise ValueError(f"HTRU2: 9 sütun (8 özellik + sınıf) bekleniyordu, {numeric.shape[1]} bulundu.")
    if numeric.isna().any().any():
        raise ValueError("HTRU2: Dosyada eksik veya sayısal olmayan değer var.")

    X = numeric.iloc[:, :8].to_numpy(dtype=np.float64)
    y = numeric.iloc[:, 8].to_numpy().astype(np.int64)
    if not set(np.unique(y).tolist()) <= {0, 1}:
        raise ValueError(f"HTRU2: Sınıf sütunu yalnızca 0/1 içermeli, bulunan: {np.unique(y)}")
    return X, y, list(HTRU2_FEATURE_NAMES)


def load_sms(
    data_dir: Optional[PathLike] = None,
    drop_duplicates: bool = False,
) -> Tuple[List[str], np.ndarray]:
    """
    SMS Spam Collection veri setini okur.

    Desteklenen biçimler
    --------------------
    * UCI ``SMSSpamCollection``: her satır ``<etiket>\\t<mesaj>`` (TAB ile ayrılmış).
      Satırlar elle bölünür; mesajlardaki tırnak işaretleri CSV ayrıştırıcısını
      bozmasın diye pandas kullanılmaz.
    * Kaggle ``spam.csv``: ``v1`` (etiket), ``v2`` (mesaj) sütunları, latin-1 kodlama.

    Parametreler
    ------------
    data_dir : str | Path | None
        Dosyanın bulunduğu klasör. ``None`` ise ``<proje>/data/raw``.
    drop_duplicates : bool, varsayılan False
        ``True`` ise metni birebir aynı olan mesajların yalnızca ilki tutulur.
        Orijinal veri setinde ~400 tekrar eden mesaj vardır; tekrarlar eğitim ve
        test bölümlerine birlikte düşerse test skorları iyimser çıkabilir.
        Varsayılan ``False`` (şartnamedeki 5.574 mesaj korunur).

    Döndürür
    --------
    texts : list[str]
        Ham mesaj metinleri.
    y : np.ndarray, şekil (n,), int64
        1 = Spam (747 örnek, ≈%13,4), 0 = Ham (4.827 örnek).
    """
    path = _find_data_file(data_dir, SMS_FILENAMES, "sms")
    labels: List[str] = []
    texts: List[str] = []

    if path.suffix.lower() == ".csv":  # Kaggle biçimi
        frame = pd.read_csv(path, encoding="latin-1")
        frame = frame.iloc[:, :2]
        labels = frame.iloc[:, 0].astype(str).str.strip().str.lower().tolist()
        texts = frame.iloc[:, 1].astype(str).tolist()
    else:  # UCI TAB-ayrılmış biçim
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue  # boş satırları atla
                if "\t" not in line:
                    raise ValueError(f"{path.name}:{line_no}. satırda TAB ayırıcı bulunamadı.")
                label, text = line.split("\t", 1)  # yalnızca İLK TAB'dan böl
                labels.append(label.strip().lower())
                texts.append(text)

    mapping = {"ham": 0, "spam": 1}
    unknown = set(labels) - set(mapping)
    if unknown:
        raise ValueError(f"SMS: Beklenmeyen etiket(ler): {sorted(unknown)}")
    y = np.array([mapping[label] for label in labels], dtype=np.int64)

    if drop_duplicates:
        seen: set = set()
        keep: List[int] = []
        for i, text in enumerate(texts):
            if text not in seen:
                seen.add(text)
                keep.append(i)
        texts = [texts[i] for i in keep]
        y = y[keep]
    return texts, y


# =============================================================================
# 4) Bölme, etiket ve mini-batch yardımcıları
# =============================================================================

def split_indices(
    y: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Katmanlı (stratified) eğitim / doğrulama / test indeksleri üretir.

    Veri yerine **indeksler** bölünür; böylece aynı bölme SMS'in BoW ve TF-IDF
    gösterimlerine birebir uygulanır ve karşılaştırma adil olur.

    Parametreler
    ------------
    y : np.ndarray
        Etiket vektörü (katmanlama için). Her bölümde sınıf oranı korunur —
        dengesiz HTRU2'de pulsar oranı (~%9) her bölümde aynı kalır.
    test_size : float, varsayılan 0.2
        Test bölümünün TÜM veriye oranı.
    val_size : float, varsayılan 0.1
        Doğrulama bölümünün TÜM veriye oranı. 0 verilirse doğrulama bölümü boş olur.
        Doğrulama bölümü hiperparametre seçimi / erken durdurma içindir; test
        bölümü yalnızca nihai raporlamada kullanılmalıdır.
    random_state : int, varsayılan 42
        Tekrarlanabilirlik için tohum.

    Döndürür
    --------
    idx_train, idx_val, idx_test : np.ndarray (int64)
    """
    y = np.asarray(y)
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size (0, 1) aralığında olmalı.")
    if not 0.0 <= val_size < 1.0 or test_size + val_size >= 1.0:
        raise ValueError("val_size >= 0 ve test_size + val_size < 1 olmalı.")

    all_idx = np.arange(len(y))
    idx_trval, idx_test = train_test_split(
        all_idx, test_size=test_size, stratify=y, random_state=random_state
    )
    if val_size > 0:
        relative_val = val_size / (1.0 - test_size)  # kalan kısma göre oran
        idx_train, idx_val = train_test_split(
            idx_trval, test_size=relative_val, stratify=y[idx_trval], random_state=random_state
        )
    else:
        idx_train, idx_val = idx_trval, np.array([], dtype=np.int64)

    return (
        np.sort(idx_train).astype(np.int64),
        np.sort(idx_val).astype(np.int64),
        np.sort(idx_test).astype(np.int64),
    )


def to_svm_labels(y: np.ndarray) -> np.ndarray:
    """
    ``{0, 1}`` etiketlerini Pegasos/SVM'in beklediği ``{-1, +1}`` biçimine çevirir.

    Kural: ``y > 0 -> +1``, aksi halde ``-1``. Zaten ``{-1, +1}`` olan girdiyi
    değiştirmez (idempotent).
    """
    return np.where(np.asarray(y) > 0, 1, -1).astype(np.int64)


def to_binary_labels(y: np.ndarray) -> np.ndarray:
    """``{-1, +1}`` (veya ``{0, 1}``) etiketlerini ``{0, 1}`` biçimine çevirir."""
    return (np.asarray(y) > 0).astype(np.int64)


def compute_class_weights(y: np.ndarray) -> Dict[int, float]:
    """
    "Dengeli" sınıf ağırlıkları: ``w_c = n / (K · n_c)`` (K = 2 sınıf).

    Dengesiz veride azınlık sınıfa (pulsar / spam) daha büyük ağırlık verir;
    MLP kaybında veya Pegasos alt-gradyanında örnek ağırlığı olarak
    kullanılabilir. Örn. HTRU2 için yaklaşık ``{0: 0.55, 1: 5.46}``.

    Parametreler
    ------------
    y : np.ndarray  — ``{0,1}`` veya ``{-1,+1}`` etiketler.

    Döndürür
    --------
    dict[int, float] : ``{0: w_negatif, 1: w_pozitif}``
    """
    y01 = to_binary_labels(y)
    n = len(y01)
    counts = np.bincount(y01, minlength=2)
    return {c: (float(n / (2.0 * counts[c])) if counts[c] > 0 else 0.0) for c in (0, 1)}


def iterate_minibatches(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: Optional[int],
    shuffle: bool = True,
    rng: Optional[np.random.Generator] = None,
    drop_last: bool = False,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    ``(X, y)`` çiftini bir epoch boyunca mini-batch'lere bölen üreteç (generator).

    ``batch_size`` değeri optimizasyon türünü belirler:

    * ``None`` veya ``>= n`` -> **Batch GD** (her adımda tüm veri)
    * ``1``                  -> **SGD** (her adımda tek örnek)
    * ``1 < batch_size < n`` -> **Mini-Batch GD**

    Parametreler
    ------------
    X : np.ndarray, şekil (n, d)
    y : np.ndarray, şekil (n,) veya (n, 1)
    batch_size : int | None
    shuffle : bool, varsayılan True
        Her epoch başında örnek sırasını karıştırır (SGD/mini-batch için önemli).
    rng : np.random.Generator | None
        Tekrarlanabilir karıştırma için üreteç. ``None`` ise yeni bir üreteç oluşturulur.
    drop_last : bool, varsayılan False
        ``True`` ise ``batch_size``'dan küçük kalan son parça atlanır.

    Üretir
    ------
    (X_batch, y_batch) : tuple[np.ndarray, np.ndarray]
    """
    n = X.shape[0]
    if n != len(y):
        raise ValueError("X ve y aynı sayıda örnek içermeli.")
    if batch_size is None or batch_size >= n:
        batch_size = n
    if batch_size < 1:
        raise ValueError("batch_size >= 1 olmalı.")
    if rng is None:
        rng = np.random.default_rng()

    order = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        batch_idx = order[start:start + batch_size]
        if drop_last and len(batch_idx) < batch_size:
            break
        yield X[batch_idx], y[batch_idx]


# =============================================================================
# 5) Sayısal ölçekleme (NumPy)
# =============================================================================

class StandardScaler:
    """
    z-skor standartlaştırma (NumPy ile sıfırdan): ``x' = (x - μ) / σ``.

    HTRU2 özellikleri çok farklı ölçeklerdedir (örn. ortalama ~100, basıklık ~0-70).
    Gradyan tabanlı yöntemlerde (MLP, Pegasos) ölçek farkı yakınsamayı yavaşlatır;
    standartlaştırma her özelliği ortalaması 0, standart sapması 1 olacak şekilde
    getirir.

    Parametreler
    ------------
    eps : float, varsayılan 1e-12
        σ bu değerden küçükse (sabit sütun) sıfıra bölmeyi önlemek için σ = 1 alınır.

    Öğrenilen öznitelikler
    ----------------------
    mean_  : np.ndarray, şekil (d,) — eğitim verisinin sütun ortalamaları (μ)
    scale_ : np.ndarray, şekil (d,) — eğitim verisinin sütun standart sapmaları (σ)
    """

    def __init__(self, eps: float = 1e-12) -> None:
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """μ ve σ değerlerini YALNIZCA verilen (eğitim) verisinden öğrenir."""
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)                      # popülasyon std (ddof=0)
        self.scale_ = np.where(std < self.eps, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Öğrenilmiş μ ve σ ile ``(X - μ) / σ`` döndürür."""
        if self.mean_ is None:
            raise RuntimeError("Önce fit() çağrılmalı.")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """``fit(X)`` ve ardından ``transform(X)``."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Standartlaştırmayı geri alır: ``x = x' · σ + μ``."""
        if self.mean_ is None:
            raise RuntimeError("Önce fit() çağrılmalı.")
        return np.asarray(X_scaled) * self.scale_ + self.mean_


# =============================================================================
# 6) Metin ön işleme ve vektörleştirme (saf Python + NumPy)
# =============================================================================

#: Kompakt İngilizce stopword listesi (dış kütüphane bağımlılığı olmadan).
ENGLISH_STOPWORDS: frozenset = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your
    yours yourself yourselves
    """.split()
)

# Normalizasyon için düzenli ifadeler (sıra önemlidir: önce URL/e-posta, sonra sayılar).
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CURRENCY_RE = re.compile(r"[£$€]")
_PHONE_RE = re.compile(r"(?<!\d)\d{7,}(?!\d)")  # 7+ haneli diziler: telefon / premium numara (harfe bitişik olsa da)
_NUMBER_RE = re.compile(r"\d+")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]+")  # ASCII harf/rakam dışındaki her şey
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class TextPreprocessor:
    """
    Ham SMS metnini temizleyip token listesine çeviren yapılandırılabilir ön işlemci.

    Uygulanan adımlar (sırasıyla)
    -----------------------------
    1. Küçük harfe çevirme (``lowercase=True`` ise).
    2. Kalıp normalizasyonu (``normalize=True`` ise) — değişken içerikli kalıplar
       tek bir sabit token'a indirgenir:

       ============================  =================
       Kalıp                         Token
       ============================  =================
       URL (http://…, www.…)         ``urltoken``
       e-posta adresi                ``emailtoken``
       £ / $ / €                     ``currencytoken``
       7+ haneli sayı (telefon)      ``phonetoken``
       diğer sayılar                 ``numtoken``
       ============================  =================

       Spam mesajlarda bu kalıplar çok sık geçer ama her örnek farklıdır
       (her telefon numarası ayrı bir kelime olurdu). Tek token'a toplamak
       sözlüğü küçültür ve "mesajda telefon numarası var" bilgisini korur.
    3. Harf/rakam dışındaki karakterlerin (noktalama, emoji vb.) boşlukla değiştirilmesi.
    4. Boşluklardan bölme (tokenization).
    5. ``min_token_len``'den kısa token'ların ve (istenirse) stopword'lerin atılması.

    Parametreler
    ------------
    lowercase : bool, varsayılan True
    normalize : bool, varsayılan True
    remove_stopwords : bool, varsayılan False
        Spam tespitinde "you", "your", "now" gibi kelimeler ayırt edici olabildiği
        için varsayılan olarak kapalıdır; deneylerde açılıp etkisi ölçülebilir.
    min_token_len : int, varsayılan 2
        Bu uzunluktan kısa token'lar atılır ("u", "r" gibi tek harfli kısaltmalar).
    stopwords : frozenset | None
        Özel stopword kümesi; ``None`` ise :data:`ENGLISH_STOPWORDS`.
    """

    lowercase: bool = True
    normalize: bool = True
    remove_stopwords: bool = False
    min_token_len: int = 2
    stopwords: Optional[frozenset] = None

    def clean(self, text: str) -> str:
        """Adım 1-3: temizlenmiş, boşlukla ayrılmış metni döndürür."""
        text = str(text)
        if self.lowercase:
            text = text.lower()
        if self.normalize:
            text = _URL_RE.sub(" urltoken ", text)
            text = _EMAIL_RE.sub(" emailtoken ", text)
            text = _CURRENCY_RE.sub(" currencytoken ", text)
            text = _PHONE_RE.sub(" phonetoken ", text)
            text = _NUMBER_RE.sub(" numtoken ", text)
        # Yalnızca ASCII harf ve rakamları tut; geri kalan her şey ayırıcıdır.
        text = _NON_ALNUM_RE.sub(" ", text)
        return _WHITESPACE_RE.sub(" ", text).strip()

    def tokenize(self, text: str) -> List[str]:
        """Adım 1-5: token listesi döndürür."""
        tokens = self.clean(text).split()
        stop = (self.stopwords if self.stopwords is not None else ENGLISH_STOPWORDS) \
            if self.remove_stopwords else frozenset()
        return [tok for tok in tokens if len(tok) >= self.min_token_len and tok not in stop]

    def __call__(self, text: str) -> List[str]:
        """``tokenize`` ile aynıdır; nesnenin fonksiyon gibi çağrılabilmesi için."""
        return self.tokenize(text)


class BagOfWordsVectorizer:
    """
    Saf Python + NumPy **Bag of Words** (terim sayımı) vektörleştirici.

    Matematiksel tanım
    ------------------
    Sözlük ``V = {t_1, …, t_|V|}`` eğitim dokümanlarından öğrenilir. Bir ``d``
    dokümanı için özellik vektörü::

        x_d[j] = count(t_j, d)              (binary=False)
        x_d[j] = 1[count(t_j, d) > 0]       (binary=True)

    Sözlükte olmayan (test verisinde ilk kez görülen) terimler yok sayılır.

    Parametreler
    ------------
    preprocessor : TextPreprocessor | Callable[[str], list[str]] | None
        Metni token listesine çeviren nesne. ``None`` ise varsayılan ``TextPreprocessor()``.
    ngram_range : tuple[int, int], varsayılan (1, 1)
        Üretilecek n-gram aralığı. ``(1, 2)`` → unigram + bigram ("free entry" gibi).
    min_df : int | float, varsayılan 2
        Bir terimin sözlüğe girmesi için geçmesi gereken en az doküman sayısı
        (``int``) ya da doküman oranı (``float``, 0-1). Yazım hatalarını ve tek
        seferlik kelimeleri eler, boyutu düşürür.
    max_df : int | float, varsayılan 1.0
        En fazla doküman sayısı/oranı. Neredeyse her dokümanda geçen (bilgi
        taşımayan) terimleri elemek için < 1.0 verilebilir.
    max_features : int | None, varsayılan None
        Verilirse, toplam frekansı en yüksek ilk ``max_features`` terim tutulur
        (eşitlikte alfabetik sıra).
    binary : bool, varsayılan False
        ``True`` ise sayım yerine var/yok (0/1) kodlaması.
    dtype : numpy dtype, varsayılan np.float32
        Çıktı matrisinin tipi. Yoğun (dense) matris döndürülür; float32 belleği yarıya indirir.

    Öğrenilen öznitelikler (``fit`` sonrası)
    ----------------------------------------
    vocabulary_ : dict[str, int]      terim → sütun indeksi (alfabetik sırada)
    feature_names_ : np.ndarray       sütun indeksine göre terimler
    document_frequency_ : np.ndarray  her terimin geçtiği eğitim dokümanı sayısı (df)
    term_frequency_ : np.ndarray      her terimin eğitim korpusundaki toplam frekansı
    n_docs_ : int                     ``fit`` edilen doküman sayısı
    """

    def __init__(
        self,
        preprocessor: Optional[Callable[[str], List[str]]] = None,
        ngram_range: Tuple[int, int] = (1, 1),
        min_df: Union[int, float] = 2,
        max_df: Union[int, float] = 1.0,
        max_features: Optional[int] = None,
        binary: bool = False,
        dtype: type = np.float32,
    ) -> None:
        lo, hi = ngram_range
        if not (1 <= lo <= hi):
            raise ValueError("ngram_range (min_n, max_n) için 1 <= min_n <= max_n olmalı.")
        if max_features is not None and max_features < 1:
            raise ValueError("max_features >= 1 veya None olmalı.")
        self.preprocessor = preprocessor if preprocessor is not None else TextPreprocessor()
        self.ngram_range = (int(lo), int(hi))
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.binary = binary
        self.dtype = dtype
        self.vocabulary_: Optional[Dict[str, int]] = None

    # ----------------------------------------------------------------- analiz
    def _ngrams(self, tokens: List[str]) -> List[str]:
        """Token listesinden ``ngram_range`` aralığındaki n-gram'ları üretir."""
        lo, hi = self.ngram_range
        if lo == hi == 1:
            return tokens
        terms: List[str] = []
        for n in range(lo, hi + 1):
            if n == 1:
                terms.extend(tokens)
            else:
                terms.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
        return terms

    def analyze(self, doc: str) -> List[str]:
        """Bir dokümanı terim listesine çevirir (ön işleme + n-gram)."""
        return self._ngrams(self.preprocessor(doc))

    @staticmethod
    def _resolve_df_bound(value: Union[int, float], n_docs: int, name: str) -> float:
        """``min_df`` / ``max_df`` değerini mutlak doküman sayısına çevirir."""
        if isinstance(value, bool):
            raise TypeError(f"{name} bool olamaz.")
        if isinstance(value, (float, np.floating)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} float ise [0, 1] aralığında olmalı.")
            return float(value) * n_docs
        if isinstance(value, (int, np.integer)):
            if value < 0:
                raise ValueError(f"{name} negatif olamaz.")
            return float(value)
        raise TypeError(f"{name} int veya float olmalı.")

    # ------------------------------------------------------------- fit / transform
    def fit(self, docs: Iterable[str]) -> "BagOfWordsVectorizer":
        """
        Sözlüğü ve doküman frekanslarını eğitim dokümanlarından öğrenir.

        Parametreler
        ------------
        docs : Iterable[str] — eğitim metinleri (YALNIZCA eğitim bölümü verilmeli).
        """
        docs = list(docs)
        n_docs = len(docs)
        if n_docs == 0:
            raise ValueError("fit için en az bir doküman gerekli.")

        doc_freq: Counter = Counter()    # df(t): t'yi içeren doküman sayısı
        term_freq: Counter = Counter()   # toplam frekans (max_features için)
        for doc in docs:
            terms = self.analyze(doc)
            term_freq.update(terms)
            doc_freq.update(set(terms))  # set -> her doküman bir kez sayılır

        min_count = self._resolve_df_bound(self.min_df, n_docs, "min_df")
        max_count = self._resolve_df_bound(self.max_df, n_docs, "max_df")
        if max_count < min_count:
            raise ValueError("max_df, min_df'e karşılık gelen sayıdan küçük olamaz.")

        kept = [t for t, c in doc_freq.items() if min_count <= c <= max_count]
        if self.max_features is not None and len(kept) > self.max_features:
            kept.sort(key=lambda t: (-term_freq[t], t))  # en sık → en az sık, eşitlikte alfabetik
            kept = kept[: self.max_features]
        if not kept:
            raise ValueError("Filtrelerden sonra sözlük boş kaldı; min_df/max_df değerlerini gevşetin.")

        kept.sort()  # deterministik sütun sırası: alfabetik
        self.vocabulary_ = {term: j for j, term in enumerate(kept)}
        self.feature_names_ = np.array(kept, dtype=object)
        self.document_frequency_ = np.array([doc_freq[t] for t in kept], dtype=np.int64)
        self.term_frequency_ = np.array([term_freq[t] for t in kept], dtype=np.int64)
        self.n_docs_ = n_docs
        return self

    def transform(self, docs: Iterable[str]) -> np.ndarray:
        """
        Dokümanları öğrenilmiş sözlükle sayım matrisine çevirir.

        Döndürür
        --------
        X : np.ndarray, şekil (n_docs, |V|), ``dtype`` tipinde yoğun matris.
        """
        if self.vocabulary_ is None:
            raise RuntimeError("Önce fit() çağrılmalı.")
        docs = list(docs)
        vocab = self.vocabulary_
        rows: List[int] = []
        cols: List[int] = []
        for i, doc in enumerate(docs):
            for term in self.analyze(doc):
                j = vocab.get(term)
                if j is not None:  # sözlük dışı terimler atlanır
                    rows.append(i)
                    cols.append(j)

        X = np.zeros((len(docs), len(vocab)), dtype=self.dtype)
        if rows:
            # np.add.at: aynı (i, j) çifti birden çok kez gelirse her birini ayrı ayrı ekler
            # (X[rows, cols] += 1 tekrarları tek sayardı).
            np.add.at(X, (np.asarray(rows), np.asarray(cols)), 1)
        if self.binary:
            X = (X > 0).astype(self.dtype)
        return X

    def fit_transform(self, docs: Iterable[str]) -> np.ndarray:
        """``fit(docs)`` + ``transform(docs)``."""
        docs = list(docs)
        return self.fit(docs).transform(docs)

    def get_feature_names(self) -> np.ndarray:
        """Sütun indeksine göre sıralı terim adları."""
        if self.vocabulary_ is None:
            raise RuntimeError("Önce fit() çağrılmalı.")
        return self.feature_names_


def _normalize_rows(X: np.ndarray, norm: Optional[str]) -> np.ndarray:
    """
    Satırları (dokümanları) normlarına böler.

    ``norm="l2"`` → ``x / ||x||₂``, ``norm="l1"`` → ``x / ||x||₁``, ``None`` → dokunmaz.
    Tamamen sıfır olan satırlar (sözlükte hiç terimi olmayan mesaj) sıfır kalır.
    """
    if norm is None:
        return X
    if norm == "l2":
        norms = np.sqrt(np.einsum("ij,ij->i", X, X))[:, None]
    elif norm == "l1":
        norms = np.abs(X).sum(axis=1, keepdims=True)
    else:
        raise ValueError("norm 'l2', 'l1' veya None olmalı.")
    norms[norms == 0.0] = 1.0
    return X / norms


class TfidfVectorizer:
    """
    Saf Python + NumPy **TF-IDF** vektörleştirici.

    Formüller (``n`` = eğitim doküman sayısı, ``df(t)`` = t'yi içeren eğitim dokümanı sayısı)
    ------------------------------------------------------------------------------------
    ::

        tf(t, d)    = count(t, d)                          (sublinear_tf=False)
                    = 1 + ln(count(t, d))   (count > 0)    (sublinear_tf=True)

        idf(t)      = ln( (1 + n) / (1 + df(t)) ) + 1      (smooth_idf=True)
                    = ln( n / df(t) ) + 1                  (smooth_idf=False)

        tfidf(t, d) = tf(t, d) · idf(t)
        x_d         ← x_d / ||x_d||₂                       (norm="l2")

    Sezgi: Bir terim bir mesajda sık (yüksek tf) ama korpusta nadir (yüksek idf)
    ise o mesaj için ayırt edicidir ("prize", "claim"). Her mesajda geçen terimlerin
    (idf → 1) ağırlığı görece düşer. L2 normalizasyonu uzun/kısa mesajları
    karşılaştırılabilir kılar.

    ``smooth_idf``: Pay ve paydaya "+1" eklemek, her terimi bir kez içeren hayali
    bir doküman eklemeye denktir; sıfıra bölmeyi önler. Dıştaki "+1", tüm
    dokümanlarda geçen terimlerin ağırlığının tamamen sıfırlanmasını engeller.

    Parametreler
    ------------
    preprocessor, ngram_range, min_df, max_df, max_features
        :class:`BagOfWordsVectorizer` ile aynı anlamdadır.
    smooth_idf : bool, varsayılan True
    sublinear_tf : bool, varsayılan False
        Tekrarlanan kelimelerin etkisini logaritmik olarak sönümler.
    norm : {"l2", "l1", None}, varsayılan "l2"
    dtype : numpy dtype, varsayılan np.float32
        Çıktı tipi (hesaplama float64'te yapılıp sonda dönüştürülür).

    Öğrenilen öznitelikler
    ----------------------
    idf_ : np.ndarray, şekil (|V|,)
    vocabulary_, feature_names_, document_frequency_, n_docs_ : iç sayaçtan.
    """

    def __init__(
        self,
        preprocessor: Optional[Callable[[str], List[str]]] = None,
        ngram_range: Tuple[int, int] = (1, 1),
        min_df: Union[int, float] = 2,
        max_df: Union[int, float] = 1.0,
        max_features: Optional[int] = None,
        smooth_idf: bool = True,
        sublinear_tf: bool = False,
        norm: Optional[str] = "l2",
        dtype: type = np.float32,
    ) -> None:
        if norm not in ("l2", "l1", None):
            raise ValueError("norm 'l2', 'l1' veya None olmalı.")
        # Ham terim sayımlarını iç BoW sayacı üretir (float64: hassas hesap için).
        self._counter = BagOfWordsVectorizer(
            preprocessor=preprocessor, ngram_range=ngram_range, min_df=min_df, max_df=max_df,
            max_features=max_features, binary=False, dtype=np.float64,
        )
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.dtype = dtype
        self.idf_: Optional[np.ndarray] = None

    # İç sayacın öğrendiklerini dışarıya aynı adlarla aç.
    @property
    def vocabulary_(self) -> Optional[Dict[str, int]]:
        """Terim → sütun indeksi sözlüğü (iç BoW sayacından)."""
        return self._counter.vocabulary_

    @property
    def feature_names_(self) -> np.ndarray:
        """Sütun sırasına göre terimler."""
        return self._counter.feature_names_

    @property
    def document_frequency_(self) -> np.ndarray:
        """Her terimin geçtiği eğitim dokümanı sayısı, df(t)."""
        return self._counter.document_frequency_

    @property
    def n_docs_(self) -> int:
        """IDF hesabında kullanılan eğitim dokümanı sayısı, n."""
        return self._counter.n_docs_

    @property
    def preprocessor(self):
        """Kullanılan metin ön işlemcisi (TextPreprocessor)."""
        return self._counter.preprocessor

    def analyze(self, doc: str) -> List[str]:
        """Bir dokümanı terim listesine çevirir (iç sayaçla aynı analiz)."""
        return self._counter.analyze(doc)

    def fit(self, docs: Iterable[str]) -> "TfidfVectorizer":
        """Sözlüğü ve IDF ağırlıklarını YALNIZCA eğitim dokümanlarından öğrenir."""
        self._counter.fit(docs)
        n = float(self._counter.n_docs_)
        df = self._counter.document_frequency_.astype(np.float64)
        if self.smooth_idf:
            self.idf_ = np.log((1.0 + n) / (1.0 + df)) + 1.0
        else:
            self.idf_ = np.log(n / df) + 1.0
        return self

    def transform(self, docs: Iterable[str]) -> np.ndarray:
        """
        Dokümanları TF-IDF matrisine çevirir.

        Döndürür
        --------
        X : np.ndarray, şekil (n_docs, |V|), satırları ``norm``'a göre normalize edilmiş.
        """
        if self.idf_ is None:
            raise RuntimeError("Önce fit() çağrılmalı.")
        tf = self._counter.transform(docs)            # (n, |V|) ham sayımlar, float64
        if self.sublinear_tf:
            nonzero = tf > 0
            tf[nonzero] = 1.0 + np.log(tf[nonzero])
        X = tf * self.idf_                            # yayın (broadcast): her sütun idf ile çarpılır
        X = _normalize_rows(X, self.norm)
        return X.astype(self.dtype, copy=False)

    def fit_transform(self, docs: Iterable[str]) -> np.ndarray:
        """``fit(docs)`` + ``transform(docs)``."""
        docs = list(docs)
        return self.fit(docs).transform(docs)

    def get_feature_names(self) -> np.ndarray:
        """Sütun indeksine göre sıralı terim adları."""
        return self._counter.get_feature_names()


# =============================================================================
# 7) Deneye hazır veri paketi
# =============================================================================

@dataclass
class DatasetSplits:
    """
    Bir deney için hazırlanmış veri paketi.

    Öznitelikler
    ------------
    name : str
        Veri gösteriminin adı: ``"HTRU2"``, ``"SMS-BoW"`` veya ``"SMS-TFIDF"``.
    X_train, X_val, X_test : np.ndarray, şekil (n_i, d)
        Özellik matrisleri (ölçeklenmiş / vektörleştirilmiş).
    y_train, y_val, y_test : np.ndarray, şekil (n_i,)
        ``{0, 1}`` etiketler. Pegasos için :func:`to_svm_labels` uygulayın.
    feature_names : list[str]
        Sütun adları (SMS için sözlük terimleri).
    class_names : tuple[str, str]
        ``(negatif sınıf adı, pozitif sınıf adı)`` — grafik etiketleri için.
    transformer : object | None
        Eğitim verisine ``fit`` edilmiş ölçekleyici veya vektörleştirici.
        Yeni veriyi aynı şekilde dönüştürmek için kullanılır.
    idx_train, idx_val, idx_test : np.ndarray
        Orijinal veri setindeki satır indeksleri (hata analizi için).
    texts_train, texts_val, texts_test : list[str] | None
        Yalnızca SMS için ham metinler (yanlış sınıflanan mesajları incelemek için).
    """

    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    class_names: Tuple[str, str]
    transformer: Optional[object] = None
    idx_train: Optional[np.ndarray] = None
    idx_val: Optional[np.ndarray] = None
    idx_test: Optional[np.ndarray] = None
    texts_train: Optional[List[str]] = None
    texts_val: Optional[List[str]] = None
    texts_test: Optional[List[str]] = None

    @property
    def n_features(self) -> int:
        """Özellik (sütun) sayısı ``d``."""
        return int(self.X_train.shape[1])

    @property
    def has_validation(self) -> bool:
        """Doğrulama bölümü boş değilse ``True``."""
        return len(self.y_val) > 0

    def summary(self) -> pd.DataFrame:
        """
        Her bölüm için örnek sayısı, pozitif sınıf oranı, özellik sayısı ve
        seyreklik (sıfır olan hücre oranı) içeren özet tablo döndürür.
        """
        rows = []
        for split, X, y in (("train", self.X_train, self.y_train),
                            ("val", self.X_val, self.y_val),
                            ("test", self.X_test, self.y_test)):
            if len(y) == 0:
                continue
            rows.append({
                "dataset": self.name,
                "split": split,
                "n_samples": int(len(y)),
                "n_positive": int(np.sum(y)),
                "positive_ratio": float(np.mean(y)),
                "n_features": int(X.shape[1]),
                "sparsity": float(np.mean(X == 0)),
            })
        return pd.DataFrame(rows)


def prepare_htru2(
    data_dir: Optional[PathLike] = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    scale: bool = True,
) -> DatasetSplits:
    """
    HTRU2'yi yükler, katmanlı böler ve (isteğe bağlı) standartlaştırır.

    Parametreler
    ------------
    data_dir : str | Path | None
        Veri klasörü; ``None`` ise ``<proje>/data/raw``.
    test_size, val_size, random_state
        Bkz. :func:`split_indices`. Varsayılan bölme: %70 eğitim / %10 doğrulama / %20 test.
    scale : bool, varsayılan True
        ``True`` ise :class:`StandardScaler` eğitim bölümüne fit edilip tüm bölümlere uygulanır.

    Döndürür
    --------
    DatasetSplits
    """
    X, y, feature_names = load_htru2(data_dir)
    idx_tr, idx_va, idx_te = split_indices(y, test_size, val_size, random_state)
    X_tr, X_va, X_te = X[idx_tr], X[idx_va], X[idx_te]

    scaler: Optional[StandardScaler] = None
    if scale:
        scaler = StandardScaler().fit(X_tr)          # μ, σ yalnızca eğitimden
        X_tr, X_va, X_te = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    return DatasetSplits(
        name="HTRU2",
        X_train=X_tr, y_train=y[idx_tr],
        X_val=X_va, y_val=y[idx_va],
        X_test=X_te, y_test=y[idx_te],
        feature_names=feature_names, class_names=HTRU2_CLASS_NAMES,
        transformer=scaler, idx_train=idx_tr, idx_val=idx_va, idx_test=idx_te,
    )


def _make_text_vectorizer(
    representation: str,
    preprocessor: Optional[Callable[[str], List[str]]],
    vectorizer_kwargs: dict,
) -> Tuple[str, Union[BagOfWordsVectorizer, TfidfVectorizer]]:
    """Gösterim adına göre (``"bow"`` / ``"tfidf"``) vektörleştirici ve görünen adı üretir."""
    rep = representation.lower().replace("-", "").replace("_", "")
    if rep == "bow":
        return "SMS-BoW", BagOfWordsVectorizer(preprocessor=preprocessor, **vectorizer_kwargs)
    if rep == "tfidf":
        return "SMS-TFIDF", TfidfVectorizer(preprocessor=preprocessor, **vectorizer_kwargs)
    raise ValueError(f"Bilinmeyen gösterim: {representation!r} ('bow' veya 'tfidf' olmalı).")


def prepare_sms_representations(
    representations: Sequence[str] = ("bow", "tfidf"),
    data_dir: Optional[PathLike] = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    drop_duplicates: bool = False,
    preprocessor: Optional[Callable[[str], List[str]]] = None,
    vectorizer_kwargs: Optional[Dict[str, dict]] = None,
) -> Dict[str, DatasetSplits]:
    """
    SMS verisini bir kez yükleyip bölerek birden fazla gösterim (BoW, TF-IDF) üretir.

    Tüm gösterimler **aynı** eğitim/doğrulama/test indekslerini kullanır; böylece
    BoW ve TF-IDF karşılaştırması yalnızca gösterim farkını ölçer.

    Parametreler
    ------------
    representations : Sequence[str], varsayılan ("bow", "tfidf")
    data_dir, test_size, val_size, random_state
        Bkz. :func:`prepare_htru2`.
    drop_duplicates : bool, varsayılan False
        Bkz. :func:`load_sms`.
    preprocessor : TextPreprocessor | None
        Tüm gösterimlerde ortak ön işlemci. ``None`` ise varsayılan ``TextPreprocessor()``.
    vectorizer_kwargs : dict[str, dict] | None
        Gösterime özel ek parametreler, örn.
        ``{"bow": {"binary": True}, "tfidf": {"sublinear_tf": True}}``.

    Döndürür
    --------
    dict[str, DatasetSplits]
        Anahtarlar gösterim adları: ``"bow"``, ``"tfidf"``.
    """
    texts, y = load_sms(data_dir, drop_duplicates=drop_duplicates)
    idx_tr, idx_va, idx_te = split_indices(y, test_size, val_size, random_state)
    t_tr = [texts[i] for i in idx_tr]
    t_va = [texts[i] for i in idx_va]
    t_te = [texts[i] for i in idx_te]
    preprocessor = preprocessor if preprocessor is not None else TextPreprocessor()
    vectorizer_kwargs = vectorizer_kwargs or {}

    output: Dict[str, DatasetSplits] = {}
    for rep in representations:
        key = rep.lower().replace("-", "").replace("_", "")
        name, vectorizer = _make_text_vectorizer(rep, preprocessor, dict(vectorizer_kwargs.get(key, {})))
        X_tr = vectorizer.fit_transform(t_tr)          # sözlük + idf yalnızca eğitimden
        X_va = vectorizer.transform(t_va)
        X_te = vectorizer.transform(t_te)
        output[key] = DatasetSplits(
            name=name,
            X_train=X_tr, y_train=y[idx_tr],
            X_val=X_va, y_val=y[idx_va],
            X_test=X_te, y_test=y[idx_te],
            feature_names=list(vectorizer.get_feature_names()), class_names=SMS_CLASS_NAMES,
            transformer=vectorizer, idx_train=idx_tr, idx_val=idx_va, idx_test=idx_te,
            texts_train=t_tr, texts_val=t_va, texts_test=t_te,
        )
    return output


def prepare_sms(
    representation: str = "tfidf",
    data_dir: Optional[PathLike] = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    drop_duplicates: bool = False,
    preprocessor: Optional[Callable[[str], List[str]]] = None,
    **vectorizer_kwargs,
) -> DatasetSplits:
    """
    SMS verisini tek bir gösterimle (BoW veya TF-IDF) hazırlar.

    Parametreler
    ------------
    representation : {"bow", "tfidf"}, varsayılan "tfidf"
    data_dir, test_size, val_size, random_state, drop_duplicates, preprocessor
        Bkz. :func:`prepare_sms_representations`.
    **vectorizer_kwargs
        Vektörleştiriciye iletilen ek parametreler, örn. ``min_df=3``,
        ``ngram_range=(1, 2)``, ``binary=True`` (BoW), ``sublinear_tf=True`` (TF-IDF).

    Döndürür
    --------
    DatasetSplits
    """
    key = representation.lower().replace("-", "").replace("_", "")
    result = prepare_sms_representations(
        representations=(key,), data_dir=data_dir, test_size=test_size, val_size=val_size,
        random_state=random_state, drop_duplicates=drop_duplicates, preprocessor=preprocessor,
        vectorizer_kwargs={key: vectorizer_kwargs},
    )
    return result[key]


def load_all_datasets(
    data_dir: Optional[PathLike] = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    drop_duplicates: bool = False,
) -> Dict[str, DatasetSplits]:
    """
    Deneylerde kullanılacak üç veri gösterimini tek çağrıda hazırlar.

    Döndürür
    --------
    dict[str, DatasetSplits]
        ``{"HTRU2": …, "SMS-BoW": …, "SMS-TFIDF": …}``
    """
    datasets = {"HTRU2": prepare_htru2(data_dir, test_size, val_size, random_state)}
    sms = prepare_sms_representations(
        ("bow", "tfidf"), data_dir, test_size, val_size, random_state, drop_duplicates
    )
    datasets["SMS-BoW"] = sms["bow"]
    datasets["SMS-TFIDF"] = sms["tfidf"]
    return datasets


# =============================================================================
# 8) Komut satırı: indir + kontrol et
# =============================================================================

def _main(argv: Optional[Sequence[str]] = None) -> None:
    """
    ``python -m src.data_utils [--download] [--data-dir KLASÖR]``

    Veri setlerini (istenirse) indirir, üç gösterimi hazırlar ve özet tablo yazdırır.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Veri setlerini indir ve hazırlık kontrolü yap.")
    parser.add_argument("--download", action="store_true", help="Eksik veri dosyalarını UCI'den indir.")
    parser.add_argument("--data-dir", default=None, help="Veri klasörü (varsayılan: data/raw).")
    args = parser.parse_args(argv)

    if args.download:
        download_datasets(args.data_dir)

    X, y, _ = load_htru2(args.data_dir)
    texts, y_sms = load_sms(args.data_dir)
    print(f"\nHTRU2 : {X.shape[0]} örnek, {X.shape[1]} özellik, pulsar = {y.sum()} (%{100 * y.mean():.2f})")
    print(f"SMS   : {len(texts)} mesaj, spam = {y_sms.sum()} (%{100 * y_sms.mean():.2f}), "
          f"tekrar eden mesaj = {len(texts) - len(set(texts))}")

    datasets = load_all_datasets(args.data_dir)
    summary = pd.concat([d.summary() for d in datasets.values()], ignore_index=True)
    with pd.option_context("display.width", 120, "display.float_format", "{:.4f}".format):
        print("\n" + summary.to_string(index=False))

    tfidf = datasets["SMS-TFIDF"]
    print(f"\nSözlük boyutu (min_df=2): {tfidf.n_features}")
    print("Örnek terimler:", ", ".join(tfidf.feature_names[:15]), "...")
    example = tfidf.texts_train[0]
    print(f"\nÖrnek mesaj : {example!r}")
    print(f"Token'lar   : {tfidf.transformer.analyze(example)}")


if __name__ == "__main__":
    _main()
