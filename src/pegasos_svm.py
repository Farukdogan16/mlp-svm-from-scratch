# -*- coding: utf-8 -*-
"""
pegasos_svm.py
==============

NumPy ile sıfırdan **Pegasos** (Primal Estimated sub-GrAdient SOlver for SVM)
— doğrusal SVM için stokastik alt-gradyan çözücü.

Kaynak: Shalev-Shwartz, S., Singer, Y., Srebro, N. & Cotter, A. (2011).
Pegasos: Primal Estimated sub-GrAdient SOlver for SVM. *Mathematical Programming*, 127, 3–30.

1) Amaç fonksiyonu (primal SVM)
-------------------------------
Etiketler ``y_i ∈ {−1, +1}``::

    f(w) = (λ/2) ‖w‖²  +  (1/n) Σ_i c_i · max(0, 1 − y_i ⟨w, x_i⟩)
           \\_________/     \\_____________________________________/
           regularization                hinge kaybı

``c_i`` örnek ağırlığıdır (sınıf ağırlığı yoksa 1). ``f`` **λ-güçlü konvekstir**
fakat hinge kaybı ``y⟨w,x⟩ = 1`` noktasında türevlenemez; bu yüzden gradyan yerine
**alt-gradyan** (sub-gradient) kullanılır.

2) Alt-gradyan
--------------
Mini-batch ``A_t`` (|A_t| = k) üzerinde amaç fonksiyonunun yaklaşığı::

    f_t(w) = (λ/2)‖w‖² + (1/k) Σ_{i∈A_t} c_i · max(0, 1 − y_i⟨w, x_i⟩)

Marjini ihlal eden örnekler ``A_t⁺ = {i ∈ A_t : y_i⟨w_t, x_i⟩ < 1}`` için hinge'in
alt-gradyanı ``−c_i y_i x_i``, diğerleri için 0'dır::

    ∇_t = λ w_t − (1/k) Σ_{i∈A_t⁺} c_i y_i x_i

3) Güncelleme (Pegasos adımı)
-----------------------------
Öğrenme oranı ``η_t = 1 / (λ t)`` ile::

    w_{t+½} = w_t − η_t ∇_t
            = (1 − η_t λ) w_t + (η_t / k) Σ_{i∈A_t⁺} c_i y_i x_i
            = (1 − 1/t) w_t   + (η_t / k) Σ_{i∈A_t⁺} c_i y_i x_i

* ``(1 − 1/t)`` çarpanı regularization'ın etkisidir (ağırlık küçültme). t = 1'de
  w tamamen sıfırlanır; adımlar ilerledikçe çarpan 1'e yaklaşır.
* ``η_t = 1/(λt)`` güçlü konvekslikten gelir: büyük λ → küçük adımlar; adım boyu
  ``1/t`` hızıyla küçülür. Bu seçimle ``Õ(1/(λε))`` iterasyonda ε-doğru çözüm
  garanti edilir ve süre veri boyutu n'den bağımsızdır.

4) Projeksiyon (isteğe bağlı)
-----------------------------
Optimum çözümün ``‖w*‖ ≤ 1/√λ`` bölgesinde olduğu gösterilebilir. Bu yüzden her
adımdan sonra w bu topa geri izdüşürülür::

    w_{t+1} = min{ 1, (1/√λ) / ‖w_{t+½}‖ } · w_{t+½}

Etkisi: Erken iterasyonlarda ``η_t`` çok büyük olduğundan (örn. λ = 1e-4, t = 1 →
η = 10⁴) ‖w‖ aşırı büyüyebilir; projeksiyon bunu sınırlayarak yakınsamayı kararlı
hale getirir. Örnek ağırlıkları kullanıldığında yarıçap ``√(mean(c)/λ)`` olur
(dengeli sınıf ağırlıklarında mean(c) = 1).

5) Son iterasyon mu, ortalama mı?
---------------------------------
Teorik garanti ortalama iterasyon için verilir; makalenin deneylerinde ise son
iterasyon ``w_{T+1}`` kullanılır. k = 1 ve küçük λ'da η_t geç iterasyonlarda bile
görece büyük kaldığından son iterasyon gürültülüdür. ``averaging=True`` ile son
yarıdaki iterasyonların ortalaması döndürülür (*suffix averaging*, Rakhlin ve ark. 2012)::

    w̄ = (1 / ⌈T/2⌉) Σ_{t > T/2} w_t

6) Bias (kesişim) terimi
------------------------
Pegasos'un orijinal formülasyonu bias içermez. Burada makalede önerilen basit yol
izlenir: her örneğe sabit bir özellik eklenir ``x̃ = [x, s]`` (``s = intercept_scaling``)
ve bias ``b = s · w_{d+1}`` olarak öğrenilir. Bu yaklaşımda bias da λ ile
regularize edilir (problem güçlü konveks kalır).

Kütüphane kısıtı
----------------
Tüm hesaplamalar yalnızca NumPy ile yapılır.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Union

import numpy as np

try:  # paket içinden kullanım
    from .data_utils import compute_class_weights, to_binary_labels, to_svm_labels
except ImportError:  # dosya doğrudan çalıştırılırsa
    from data_utils import compute_class_weights, to_binary_labels, to_svm_labels

__all__ = ["PegasosSVM", "LR_SCHEDULES", "learning_rate_at"]

#: Desteklenen öğrenme oranı planları.
LR_SCHEDULES = ("pegasos", "constant", "invsqrt")


def learning_rate_at(t: int, lam: float, schedule: str = "pegasos", eta0: float = 0.1) -> float:
    """
    t. iterasyondaki öğrenme oranı η_t.

    Planlar
    -------
    ``"pegasos"``  : ``η_t = 1 / (λ t)``    — makaledeki standart seçim.
    ``"constant"`` : ``η_t = η₀``           — karşılaştırma için sabit adım.
    ``"invsqrt"``  : ``η_t = η₀ / √t``      — genel konveks SGD için klasik seçim.

    Parametreler
    ------------
    t : int (≥ 1) — iterasyon numarası.
    lam : float — regularization katsayısı λ.
    schedule : str — plan adı.
    eta0 : float — ``constant`` / ``invsqrt`` için başlangıç adımı.
    """
    if schedule == "pegasos":
        return 1.0 / (lam * t)
    if schedule == "constant":
        return eta0
    if schedule == "invsqrt":
        return eta0 / math.sqrt(t)
    raise ValueError(f"Bilinmeyen lr_schedule: {schedule!r} (seçenekler: {LR_SCHEDULES})")


class PegasosSVM:
    """
    Pegasos ile eğitilen doğrusal SVM (mini-batch sürümü).

    Parametreler
    ------------
    lam : float, varsayılan 1e-4
        Regularization katsayısı λ (> 0). Büyük λ → daha geniş marj, daha basit
        model (underfitting riski); küçük λ → eğitim verisine daha sıkı uyum.
    batch_size : int, varsayılan 1
        Mini-batch büyüklüğü k. k = 1 makaledeki temel Pegasos'tur. Büyük k daha az
        gürültülü alt-gradyan verir ama iterasyon başına maliyet artar.
    epochs : int, varsayılan 10
        Toplam iterasyon ``T = epochs · ⌈n / k⌉`` olarak belirlenir (her örnek
        ortalama ``epochs`` kez görülür). ``max_iter`` verilirse yok sayılır.
    max_iter : int | None, varsayılan None
        Doğrudan iterasyon sayısı T.
    projection : bool, varsayılan True
        Her adımdan sonra w'yi yarıçapı ``1/√λ`` olan topa izdüşür.
    fit_intercept : bool, varsayılan True
        Sabit özellik ekleyerek bias öğren (bkz. modül açıklaması, bölüm 5).
    intercept_scaling : float, varsayılan 1.0 — eklenen sabit özelliğin değeri.
    lr_schedule : {"pegasos", "constant", "invsqrt"}, varsayılan "pegasos"
        Öğrenme oranı planı; bkz. :func:`learning_rate_at`.
    eta0 : float, varsayılan 0.1 — ``constant`` / ``invsqrt`` için başlangıç adımı
        (``η₀ λ < 1`` olmalı, aksi halde küçültme çarpanı negatif olur).
    averaging : bool, varsayılan False
        True ise son yarıdaki iterasyonların ortalaması model olarak döndürülür
        (bkz. modül açıklaması, bölüm 5). ``history_`` anlık iterasyonu izlemeye devam eder.
    sampling : {"uniform", "permutation"}, varsayılan "uniform"
        ``"uniform"``: her iterasyonda A_t rastgele seçilir (makaledeki gibi; aynı
        örnek tekrar seçilebilir). ``"permutation"``: her epoch'ta veri karıştırılıp
        sırayla bölünür (her örnek epoch başına tam bir kez görülür).
    class_weight : None | "balanced" | dict[int, float], varsayılan None
        Hinge kaybında örnek ağırlıkları ``c_i`` ({0,1} etiket anahtarlarıyla).
    n_eval_points : int, varsayılan 80
        Eğitim boyunca amaç fonksiyonunun TÜM eğitim verisinde ölçüleceği nokta
        sayısı (logaritmik + doğrusal aralıklı). Yakınsama grafikleri bu noktalardan çizilir.
    random_state : int | None — örnekleme tohumu.
    verbose : int, varsayılan 0 — >0 ise ölçüm noktalarında ilerleme yazar.

    Öğrenilen öznitelikler
    ----------------------
    coef_ : np.ndarray, şekil (d,) — ağırlık vektörü w (bias hariç).
    intercept_ : float — bias b.
    w_ : np.ndarray — (bias dahil) genişletilmiş ağırlık vektörü.
    radius_ : float — projeksiyon yarıçapı ``√(mean(c)/λ)``.
    n_iter_ : int — yapılan iterasyon sayısı T.
    n_projections_ : int — projeksiyonun w'yi gerçekten küçülttüğü adım sayısı.
    final_objective_ : float — döndürülen w (ortalama alındıysa w̄) için eğitim f(w).
    history_ : dict[str, list] — ölçüm noktalarında:
        ``iteration`` (t), ``epoch`` (t·k/n), ``objective`` f(w), ``hinge_loss``,
        ``w_norm`` ‖w‖, ``eta`` η_t, ``n_projections`` (kümülatif),
        ``val_hinge`` (doğrulama hinge kaybı), ``time_s`` (kümülatif optimizasyon süresi).
        t = 0 başlangıç (w = 0) noktasıdır.
    train_time_ : float — saf optimizasyon süresi (saniye). Yakınsama grafiği için yapılan
        amaç fonksiyonu ölçümleri DAHİL DEĞİLDİR (``monitor_time_`` olarak ayrıca tutulur).
    """

    def __init__(
        self,
        lam: float = 1e-4,
        batch_size: int = 1,
        epochs: int = 10,
        max_iter: Optional[int] = None,
        projection: bool = True,
        fit_intercept: bool = True,
        intercept_scaling: float = 1.0,
        lr_schedule: str = "pegasos",
        eta0: float = 0.1,
        averaging: bool = False,
        sampling: str = "uniform",
        class_weight: Optional[Union[str, Dict[int, float]]] = None,
        n_eval_points: int = 80,
        random_state: Optional[int] = None,
        verbose: int = 0,
    ) -> None:
        if lam <= 0:
            raise ValueError("lam (λ) > 0 olmalı.")
        if batch_size < 1:
            raise ValueError("batch_size >= 1 olmalı.")
        if lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule {LR_SCHEDULES} içinden olmalı.")
        if lr_schedule != "pegasos" and eta0 * lam >= 1.0:
            raise ValueError("eta0 · lam < 1 olmalı (aksi halde (1 − ηλ) ≤ 0 olur).")
        if sampling not in ("uniform", "permutation"):
            raise ValueError("sampling 'uniform' veya 'permutation' olmalı.")
        if max_iter is None and epochs < 1:
            raise ValueError("epochs >= 1 olmalı (veya max_iter verin).")
        self.lam = float(lam)
        self.batch_size = int(batch_size)
        self.epochs = epochs
        self.max_iter = max_iter
        self.projection = bool(projection)
        self.fit_intercept = bool(fit_intercept)
        self.intercept_scaling = float(intercept_scaling)
        self.lr_schedule = lr_schedule
        self.eta0 = float(eta0)
        self.averaging = bool(averaging)
        self.sampling = sampling
        self.class_weight = class_weight
        self.n_eval_points = int(n_eval_points)
        self.random_state = random_state
        self.verbose = int(verbose)
        self.w_: Optional[np.ndarray] = None

    # ------------------------------------------------------------ yardımcılar
    def get_params(self) -> Dict:
        """Kurucu parametrelerini sözlük olarak döndürür."""
        keys = ("lam", "batch_size", "epochs", "max_iter", "projection", "fit_intercept",
                "intercept_scaling", "lr_schedule", "eta0", "averaging", "sampling", "class_weight",
                "n_eval_points", "random_state")
        return {k: getattr(self, k) for k in keys}

    def _augment(self, X: np.ndarray) -> np.ndarray:
        """``fit_intercept=True`` ise X'e sabit sütun ekler: ``[X, s]``."""
        if not self.fit_intercept:
            return X
        const = np.full((X.shape[0], 1), self.intercept_scaling, dtype=X.dtype)
        return np.hstack([X, const])

    def _sample_weights(self, y01: np.ndarray) -> np.ndarray:
        """``class_weight`` ayarına göre örnek ağırlıkları ``c_i``."""
        if self.class_weight is None:
            return np.ones(len(y01), dtype=np.float64)
        if isinstance(self.class_weight, str):
            if self.class_weight != "balanced":
                raise ValueError("class_weight 'balanced', dict veya None olmalı.")
            cw = compute_class_weights(y01)
        else:
            cw = {int(k): float(v) for k, v in self.class_weight.items()}
        return np.where(y01 > 0, cw.get(1, 1.0), cw.get(0, 1.0)).astype(np.float64)

    def _eval_schedule(self, T: int) -> np.ndarray:
        """Ölçüm iterasyonları: log + doğrusal aralıklı, tekrarsız, T dahil."""
        half = max(2, self.n_eval_points // 2)
        geo = np.geomspace(1, T, num=half)
        lin = np.linspace(1, T, num=half)
        points = np.unique(np.concatenate([np.round(geo), np.round(lin), [T]]).astype(np.int64))
        return points[(points >= 1) & (points <= T)]

    @staticmethod
    def _objective_parts(Xa: np.ndarray, y_pm: np.ndarray, c: np.ndarray, w: np.ndarray,
                         lam: float) -> tuple:
        """``(f(w), hinge)`` — genişletilmiş X ile tüm veri üzerinde."""
        margins = y_pm * (Xa @ w)
        hinge = float(np.mean(c * np.maximum(0.0, 1.0 - margins)))
        return 0.5 * lam * float(w @ w) + hinge, hinge

    # ------------------------------------------------------------------- eğitim
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> "PegasosSVM":
        """
        Pegasos algoritmasıyla w'yi öğrenir.

        Parametreler
        ------------
        X : np.ndarray, şekil (n, d) — eğitim özellikleri.
        y : np.ndarray, şekil (n,) — {0,1} veya {-1,+1} etiketler (içeride {-1,+1}'e çevrilir).
        X_val, y_val : doğrulama verisi (isteğe bağlı) — ölçüm noktalarında doğrulama
            hinge kaybı kaydedilir.

        Döndürür
        --------
        self
        """
        X = np.asarray(X)
        dtype = np.float32 if X.dtype == np.float32 else np.float64
        X = X.astype(dtype, copy=False)
        y_arr = np.asarray(y).ravel()
        self._label_mode = "pm1" if np.any(y_arr < 0) else "01"
        y_pm = to_svm_labels(y_arr).astype(dtype)
        c = self._sample_weights(to_binary_labels(y_arr)).astype(dtype)
        yc = y_pm * c                                         # c_i · y_i (güncellemede kullanılır)

        Xa = self._augment(X)
        n, d = Xa.shape
        k = min(self.batch_size, n)
        steps_per_epoch = math.ceil(n / k)
        T = int(self.max_iter) if self.max_iter is not None else int(self.epochs * steps_per_epoch)
        if T < 1:
            raise ValueError("Toplam iterasyon sayısı en az 1 olmalı.")
        lam = self.lam
        radius = math.sqrt(float(np.mean(c)) / lam)
        rng = np.random.default_rng(self.random_state)

        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            Xv = self._augment(np.asarray(X_val, dtype=dtype))
            yv = to_svm_labels(y_val).astype(dtype)
            cv = np.ones(len(yv), dtype=dtype)

        w = np.zeros(d, dtype=dtype)
        eval_points = self._eval_schedule(T)
        next_eval = 0
        hist: Dict[str, List[float]] = {key: [] for key in (
            "iteration", "epoch", "objective", "hinge_loss", "w_norm", "eta",
            "n_projections", "val_hinge", "time_s")}
        n_proj = 0
        avg_start = T // 2 + 1                 # ortalamaya dahil edilecek ilk iterasyon
        w_avg = np.zeros(d, dtype=dtype) if self.averaging else None
        n_avg = 0
        self.monitor_time_ = 0.0
        start = time.perf_counter()

        def record(t: int, eta: float) -> None:
            """t. iterasyondaki durumu ``history_``'ye yazar (süresi eğitime sayılmaz)."""
            t_in = time.perf_counter()
            elapsed = t_in - start - self.monitor_time_
            obj, hinge = self._objective_parts(Xa, y_pm, c, w, lam)
            vh = self._objective_parts(Xv, yv, cv, w, lam)[1] if has_val else float("nan")
            for key, val in (("iteration", t), ("epoch", t * k / n), ("objective", obj),
                             ("hinge_loss", hinge), ("w_norm", float(np.sqrt(w @ w))), ("eta", eta),
                             ("n_projections", n_proj), ("val_hinge", vh), ("time_s", elapsed)):
                hist[key].append(val)
            self.monitor_time_ += time.perf_counter() - t_in
            if self.verbose:
                print(f"t={t:>9d} | f(w)={obj:.5f} | ‖w‖={hist['w_norm'][-1]:.3f} | η={eta:.3g}")

        # Örnek indeks akışı: k = 1'de önceden toplu üretim (döngü hızlanır).
        if self.sampling == "permutation":
            def batch_stream():
                """Her epoch yeni permütasyon; sırayla k'lık parçalar."""
                while True:
                    order = rng.permutation(n)
                    for s in range(0, n, k):
                        yield order[s:s + k]
            stream = batch_stream()
            next_batch = lambda: next(stream)  # noqa: E731
        elif k == 1:
            single = rng.integers(0, n, size=T)
        else:
            next_batch = lambda: rng.choice(n, size=k, replace=False)  # noqa: E731

        record(0, float("nan"))  # t = 0: w = 0 → f(0) = mean(c)
        for t in range(1, T + 1):
            eta = learning_rate_at(t, lam, self.lr_schedule, self.eta0)
            shrink = 1.0 - eta * lam                                  # (1 − η_t λ)

            if k == 1 and self.sampling == "uniform":
                i = single[t - 1]
                xi = Xa[i]
                violated = y_pm[i] * (xi @ w) < 1.0                   # marjin ihlali? (w_t ile)
                w *= shrink                                           # regularization adımı
                if violated:
                    w += (eta * yc[i]) * xi                           # hinge alt-gradyanı adımı
            else:
                idx = next_batch()
                Xb = Xa[idx]
                viol = y_pm[idx] * (Xb @ w) < 1.0                     # A_t⁺ maskesi
                w *= shrink
                if viol.any():
                    w += (eta / len(idx)) * (yc[idx][viol] @ Xb[viol])

            if self.projection:                                       # ‖w‖ ≤ 1/√λ topuna izdüşüm
                norm = math.sqrt(float(w @ w))
                if norm > radius:
                    w *= radius / norm
                    n_proj += 1

            if w_avg is not None and t >= avg_start:                 # w̄ ← w̄ + (w_t − w̄)/m
                n_avg += 1
                w_avg += (w - w_avg) / n_avg

            if next_eval < len(eval_points) and t == eval_points[next_eval]:
                record(t, eta)
                next_eval += 1

        self.train_time_ = time.perf_counter() - start - self.monitor_time_
        if w_avg is not None:
            w = w_avg
        self.w_ = w
        self.final_objective_ = self._objective_parts(Xa, y_pm, c, w, lam)[0]
        if self.fit_intercept:
            self.coef_ = w[:-1].copy()
            self.intercept_ = float(w[-1] * self.intercept_scaling)
        else:
            self.coef_ = w.copy()
            self.intercept_ = 0.0
        self.radius_ = radius
        self.n_iter_ = T
        self.n_projections_ = n_proj
        self.history_ = hist
        return self

    # ------------------------------------------------------------------ tahmin
    def _check_fitted(self) -> None:
        """Model eğitilmemişse hata verir."""
        if self.w_ is None:
            raise RuntimeError("Model henüz eğitilmedi (fit çağırın).")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Karar değeri ``⟨w, x⟩ + b`` (şekil (n,)); işareti sınıfı, büyüklüğü güveni verir."""
        self._check_fitted()
        X = np.asarray(X, dtype=self.coef_.dtype)
        return (X @ self.coef_ + self.intercept_).astype(np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Sınıf tahmini: karar değeri ≥ 0 → pozitif sınıf.

        Dönüş etiketi ``fit``'e verilen biçimdedir: {0,1} ile eğitildiyse {0,1},
        {-1,+1} ile eğitildiyse {-1,+1}.
        """
        positive = self.decision_function(X) >= 0.0
        if self._label_mode == "pm1":
            return np.where(positive, 1, -1).astype(np.int64)
        return positive.astype(np.int64)

    def objective(self, X: np.ndarray, y: np.ndarray) -> float:
        """Verilen veri üzerinde primal amaç fonksiyonu ``f(w)`` (fit'teki örnek ağırlıklarıyla)."""
        self._check_fitted()
        X = np.asarray(X, dtype=self.w_.dtype)
        y_arr = np.asarray(y).ravel()
        c = self._sample_weights(to_binary_labels(y_arr))
        return self._objective_parts(self._augment(X), to_svm_labels(y_arr), c, self.w_, self.lam)[0]

    def summary(self) -> str:
        """Model ayarlarını ve eğitim özetini okunaklı metin olarak döndürür."""
        self._check_fitted()
        return (f"PegasosSVM λ={self.lam} | k={self.batch_size} | T={self.n_iter_} | "
                f"lr={self.lr_schedule}{' +ortalama' if self.averaging else ''} | projeksiyon={'açık' if self.projection else 'kapalı'} "
                f"({self.n_projections_} kez) | ‖w‖={np.linalg.norm(self.w_):.3f} "
                f"(yarıçap {self.radius_:.3f}) | f(w)={self.final_objective_:.5f}")

    def __repr__(self) -> str:
        return (f"PegasosSVM(lam={self.lam}, batch_size={self.batch_size}, epochs={self.epochs}, "
                f"max_iter={self.max_iter}, projection={self.projection}, "
                f"lr_schedule={self.lr_schedule!r})")
