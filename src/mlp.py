# -*- coding: utf-8 -*-
"""
mlp.py
======

NumPy ile sıfırdan **Multi-Layer Perceptron (MLP)** — ikili sınıflandırma.

Mimari
------
``d → h_1 → h_2 → … → h_{L-1} → 1``

Gizli katmanlarda seçilebilir aktivasyon ``g`` (sigmoid, tanh, ReLU, Leaky ReLU),
çıkışta tek nöronlu **sigmoid** (pozitif sınıf olasılığı ``ŷ = P(y=1 | x)``).

Notasyon
--------
* ``m``            : mini-batch'teki örnek sayısı (Batch GD'de m = n)
* ``A_0 = X``      : giriş matrisi, şekil (m, d)
* ``W_l, b_l``     : l. katmanın ağırlık (h_{l-1} × h_l) ve bias (1 × h_l) parametreleri
* ``Z_l``          : l. katmanın aktivasyon öncesi değerleri (pre-activation)
* ``A_l``          : l. katmanın çıktısı
* ``s_i``          : örnek ağırlığı (sınıf ağırlığı yoksa 1)
* ``λ``            : L2 regularization katsayısı (``l2`` parametresi)

1) Forward Propagation
----------------------
::

    Z_l = A_{l-1} W_l + b_l          (l = 1 … L)
    A_l = g(Z_l)                     (gizli katmanlar, l < L)
    ŷ   = σ(Z_L) = 1 / (1 + e^{-Z_L}) (çıkış katmanı)

2) Loss Calculation (amaç fonksiyonu)
-------------------------------------
Ağırlıklı ikili çapraz entropi (BCE) + L2 cezası::

    J(W) = (1/m) Σ_i s_i · [ −y_i log ŷ_i − (1 − y_i) log(1 − ŷ_i) ]  +  (λ/2) Σ_l ‖W_l‖²_F

Sayısal kararlılık için BCE, olasılık yerine logit ``z`` üzerinden hesaplanır:
``ℓ(z, y) = log(1 + e^z) − y·z``  (``np.logaddexp(0, z) − y·z``). Böylece
``log(0)`` hatası oluşmaz. Bias terimleri regularize edilmez.

3) Backpropagation ve 4) Chain Rule
-----------------------------------
Zincir kuralı: ``∂J/∂W_l = ∂J/∂Z_l · ∂Z_l/∂W_l``. Hata sinyali ``δ_l = ∂J/∂Z_l``
çıkıştan girişe doğru taşınır.

* Çıkış katmanı — sigmoid + BCE birleşince türev sadeleşir::

      δ_L = ∂J/∂Z_L = (1/m) · s ⊙ (ŷ − y)

  (∂ℓ/∂ŷ = (ŷ − y)/(ŷ(1 − ŷ)) ve ∂ŷ/∂Z = ŷ(1 − ŷ) çarpılınca payda sadeleşir.)

* Gizli katmanlar (l = L−1 … 1)::

      ∂J/∂A_l = δ_{l+1} W_{l+1}ᵀ
      δ_l     = ∂J/∂A_l ⊙ g'(Z_l)          ← aktivasyonun türevi BURADA girer

5) Gradient Calculation
-----------------------
::

    ∂J/∂W_l = A_{l-1}ᵀ δ_l + λ W_l         (L2 cezasının türevi: λ W_l)
    ∂J/∂b_l = Σ_i δ_l[i, :]                (satırlar üzerinden toplam)

6) Weight ve Bias Update
------------------------
* Gradient Descent (Batch / SGD / Mini-Batch)::

      θ ← θ − η ∇θ J

  Üçü arasındaki tek fark gradyanın kaç örnekten hesaplandığıdır (``batch_size``):
  Batch GD = tüm n örnek, SGD = 1 örnek, Mini-Batch = m örnek.
* Momentum (β ≈ 0.9)::

      v ← β v − η ∇θ J ;   θ ← θ + v

  Geçmiş gradyanların üstel ortalaması salınımı sönümler, tutarlı yönde hızlanır.
* Adam (β1 = 0.9, β2 = 0.999, ε = 1e-8)::

      m ← β1 m + (1 − β1) g ;      v ← β2 v + (1 − β2) g²
      m̂ = m / (1 − β1^t) ;         v̂ = v / (1 − β2^t)        (bias düzeltmesi)
      θ ← θ − η m̂ / (√v̂ + ε)

  Her parametre için ayrı (uyarlanır) adım boyu kullanır.

L2 cezalı güncelleme açıkça yazılırsa: ``W ← (1 − ηλ) W − η A_{l-1}ᵀ δ_l`` —
yani her adımda ağırlıklar önce ``(1 − ηλ)`` oranında küçültülür (*weight decay*).

Aktivasyon fonksiyonu değişince algoritmada ne değişir?
-------------------------------------------------------
Forward'da yalnızca ``A_l = g(Z_l)``, backward'da yalnızca ``g'(Z_l)`` çarpanı
değişir; güncelleme formülü aynıdır. Ancak ``g'`` gradyanın büyüklüğünü belirler:

=============  ===========================  ===========  ==========================================
Aktivasyon     g(z)                         g'(z)        Gradyana etkisi
=============  ===========================  ===========  ==========================================
Sigmoid        1 / (1 + e^{-z})             a(1 − a)     en fazla 0.25 → derin ağlarda katman
                                                         başına ≥4× küçülme (vanishing gradient);
                                                         çıktı sıfır merkezli değil
Tanh           tanh(z)                      1 − a²       en fazla 1, sıfır merkezli; uçlarda yine doyar
ReLU           max(0, z)                    1[z > 0]     pozitif bölgede gradyan aynen geçer (hızlı);
                                                         z ≤ 0'da 0 → "ölü nöron" riski
Leaky ReLU     z (z>0), αz (z≤0)            1 veya α     negatif bölgede de küçük gradyan (α) akar
=============  ===========================  ===========  ==========================================

Bu yüzden başlatma yöntemi aktivasyonla eşleştirilir: **Xavier** (Glorot, 2010)
sigmoid/tanh için ``Var(W) = 2/(fan_in + fan_out)``, **He** (2015) ReLU ailesi
için ``Var(W) = 2/fan_in`` — katmanlar boyunca sinyal varyansını korumayı amaçlar.
Küçük sabit ölçekli **Random** başlatma (σ = 0.01) derin ağlarda sinyali söndürür.

Kütüphane kısıtı
----------------
Bu modüldeki tüm hesaplamalar yalnızca NumPy ile yapılır.
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:  # paket içinden (python -m src.experiments) kullanım
    from .data_utils import compute_class_weights, iterate_minibatches, to_binary_labels
except ImportError:  # dosya doğrudan çalıştırılırsa
    from data_utils import compute_class_weights, iterate_minibatches, to_binary_labels

__all__ = [
    "sigmoid", "Activation", "Sigmoid", "Tanh", "ReLU", "LeakyReLU", "get_activation",
    "INIT_METHODS", "initialize_weights",
    "Optimizer", "GradientDescent", "MomentumOptimizer", "AdamOptimizer", "make_optimizer",
    "MLP", "gradient_check",
]


# =============================================================================
# 1) Aktivasyon fonksiyonları
# =============================================================================

def sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sayısal olarak kararlı sigmoid: ``σ(z) = 1 / (1 + e^{-z})``.

    ``exp(−log(1 + e^{−z}))`` biçiminde hesaplanır; büyük |z| değerlerinde taşma
    (overflow) uyarısı üretmez. Giriş tipini (float32/float64) korur.
    """
    return np.exp(-np.logaddexp(0.0, -z))


class Activation:
    """
    Aktivasyon fonksiyonu arayüzü.

    Alt sınıflar iki metot uygular:

    * ``forward(z)``        → ``a = g(z)``
    * ``derivative(z, a)``  → ``g'(z)``; hesap kolaylığı için ileri geçişte bulunan
      ``a`` da verilir (sigmoid ve tanh türevi ``a`` cinsinden ucuzdur).
    """

    name: str = "base"

    def forward(self, z: np.ndarray) -> np.ndarray:
        """``g(z)`` değerini döndürür."""
        raise NotImplementedError

    def derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``g'(z)`` değerini döndürür (``a = g(z)``)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class Sigmoid(Activation):
    """Sigmoid: ``g(z) = 1/(1+e^{-z})``, ``g'(z) = a(1 − a)`` (en fazla 0.25)."""

    name = "sigmoid"

    def forward(self, z: np.ndarray) -> np.ndarray:
        """``σ(z)``."""
        return sigmoid(z)

    def derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``a(1 − a)``."""
        return a * (1.0 - a)


class Tanh(Activation):
    """Hiperbolik tanjant: ``g(z) = tanh(z)``, ``g'(z) = 1 − a²`` (sıfır merkezli)."""

    name = "tanh"

    def forward(self, z: np.ndarray) -> np.ndarray:
        """``tanh(z)``."""
        return np.tanh(z)

    def derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``1 − a²``."""
        return 1.0 - a * a


class ReLU(Activation):
    """ReLU: ``g(z) = max(0, z)``, ``g'(z) = 1[z > 0]`` (z = 0'da alt-gradyan olarak 0)."""

    name = "relu"

    def forward(self, z: np.ndarray) -> np.ndarray:
        """``max(0, z)``."""
        return np.maximum(z, 0)

    def derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``1[z > 0]``."""
        return (z > 0).astype(z.dtype)


class LeakyReLU(Activation):
    """
    Leaky ReLU: ``g(z) = z`` (z > 0), ``αz`` (z ≤ 0); ``g'(z) = 1`` veya ``α``.

    Parametreler
    ------------
    alpha : float, varsayılan 0.01 — negatif bölgedeki eğim.
    """

    name = "leaky_relu"

    def __init__(self, alpha: float = 0.01) -> None:
        if alpha < 0:
            raise ValueError("alpha >= 0 olmalı.")
        self.alpha = float(alpha)

    def forward(self, z: np.ndarray) -> np.ndarray:
        """``z`` (z > 0) veya ``αz``."""
        return np.where(z > 0, z, self.alpha * z)

    def derivative(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``1`` (z > 0) veya ``α``."""
        return np.where(z > 0, 1.0, self.alpha).astype(z.dtype)

    def __repr__(self) -> str:
        return f"LeakyReLU(alpha={self.alpha})"


def get_activation(name: str, leaky_alpha: float = 0.01) -> Activation:
    """
    Ada göre aktivasyon nesnesi döndürür.

    Parametreler
    ------------
    name : {"sigmoid", "tanh", "relu", "leaky_relu"}
    leaky_alpha : float — yalnızca Leaky ReLU için eğim.
    """
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key == "sigmoid":
        return Sigmoid()
    if key == "tanh":
        return Tanh()
    if key == "relu":
        return ReLU()
    if key in ("leaky_relu", "leakyrelu"):
        return LeakyReLU(leaky_alpha)
    raise ValueError(f"Bilinmeyen aktivasyon: {name!r}")


# =============================================================================
# 2) Ağırlık başlatma
# =============================================================================

#: Desteklenen başlatma yöntemleri.
INIT_METHODS: Tuple[str, ...] = ("random", "xavier", "he")


def initialize_weights(
    method: str,
    fan_in: int,
    fan_out: int,
    rng: np.random.Generator,
    random_scale: float = 0.01,
    dtype: type = np.float64,
) -> np.ndarray:
    """
    Bir katmanın ağırlık matrisini (fan_in × fan_out) başlatır.

    Yöntemler
    ---------
    ``"random"`` : ``W ~ N(0, random_scale²)`` — küçük sabit ölçekli rastgele başlatma.
        Katman sayısı arttıkça aktivasyonların varyansı söner.
    ``"xavier"`` : ``W ~ U(−r, r)``, ``r = √(6 / (fan_in + fan_out))`` → ``Var = 2/(fan_in+fan_out)``.
        Glorot & Bengio (2010); sigmoid/tanh için tasarlanmıştır.
    ``"he"``     : ``W ~ N(0, 2 / fan_in)``.
        He ve ark. (2015); ReLU yarısını sıfırladığı için varyans 2 ile telafi edilir.

    Parametreler
    ------------
    method : str — ``INIT_METHODS`` içinden.
    fan_in, fan_out : int — katmanın giriş ve çıkış nöron sayıları.
    rng : np.random.Generator — tekrarlanabilirlik için üreteç.
    random_scale : float — yalnızca ``"random"`` için standart sapma.
    dtype : numpy dtype — dönen matrisin tipi.
    """
    key = method.lower()
    if key == "random":
        W = rng.normal(0.0, random_scale, size=(fan_in, fan_out))
    elif key in ("xavier", "glorot"):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        W = rng.uniform(-limit, limit, size=(fan_in, fan_out))
    elif key in ("he", "kaiming"):
        W = rng.normal(0.0, math.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
    else:
        raise ValueError(f"Bilinmeyen başlatma yöntemi: {method!r} (seçenekler: {INIT_METHODS})")
    return W.astype(dtype, copy=False)


# =============================================================================
# 3) Optimizasyon yöntemleri (parametreleri YERİNDE günceller)
# =============================================================================

class Optimizer:
    """
    Optimizasyon yöntemi arayüzü.

    ``step(params, grads)`` her parametre dizisini kendi gradyanıyla yerinde
    (in-place) günceller; ``params[i]`` ile ``grads[i]`` aynı şekle sahiptir.

    Parametreler
    ------------
    learning_rate : float — öğrenme oranı η (> 0).
    """

    def __init__(self, learning_rate: float) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate > 0 olmalı.")
        self.learning_rate = float(learning_rate)

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        """Bir güncelleme adımı uygular."""
        raise NotImplementedError


class GradientDescent(Optimizer):
    """
    Düz gradyan inişi: ``θ ← θ − η g``.

    Batch GD, SGD ve Mini-Batch GD'nin üçü de bu sınıfı kullanır; aralarındaki fark
    MLP'nin ``batch_size`` parametresiyle belirlenir.
    """

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        """``θ ← θ − η g``."""
        lr = self.learning_rate
        for p, g in zip(params, grads):
            p -= lr * g


class MomentumOptimizer(Optimizer):
    """
    Momentum'lu gradyan inişi (klasik / Polyak "heavy ball")::

        v ← β v − η g
        θ ← θ + v

    Parametreler
    ------------
    learning_rate : float — η.
    momentum : float, varsayılan 0.9 — β; geçmiş adımların ne kadarının korunacağı.
        Sabit gradyanda etkin adım boyu ``η / (1 − β)`` olur (β = 0.9 → 10η).
    """

    def __init__(self, learning_rate: float, momentum: float = 0.9) -> None:
        super().__init__(learning_rate)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum [0, 1) aralığında olmalı.")
        self.momentum = float(momentum)
        self.velocities: Optional[List[np.ndarray]] = None

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        """``v ← βv − ηg ; θ ← θ + v``."""
        if self.velocities is None:
            self.velocities = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.velocities):
            v *= self.momentum
            v -= self.learning_rate * g
            p += v


class AdamOptimizer(Optimizer):
    """
    Adam (Kingma & Ba, 2015)::

        m ← β1 m + (1 − β1) g            (1. moment: gradyan ortalaması)
        v ← β2 v + (1 − β2) g²           (2. moment: gradyan karesi ortalaması)
        m̂ = m / (1 − β1^t),  v̂ = v / (1 − β2^t)   (başlangıçtaki sıfır yanlılığının düzeltilmesi)
        θ ← θ − η m̂ / (√v̂ + ε)

    Parametreler
    ------------
    learning_rate : float — η (tipik 1e-3).
    beta1, beta2 : float — moment sönüm katsayıları.
    epsilon : float — sıfıra bölmeyi önleyen küçük sabit.
    """

    def __init__(self, learning_rate: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, epsilon: float = 1e-8) -> None:
        super().__init__(learning_rate)
        self.beta1, self.beta2, self.epsilon = float(beta1), float(beta2), float(epsilon)
        self.m: Optional[List[np.ndarray]] = None
        self.v: Optional[List[np.ndarray]] = None
        self.t = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        """Bias düzeltmeli Adam adımı."""
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        correction1 = 1.0 - b1 ** self.t
        correction2 = 1.0 - b2 ** self.t
        step_size = self.learning_rate / correction1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            # θ ← θ − η · (m / c1) / (√(v / c2) + ε)
            p -= step_size * m / (np.sqrt(v / correction2) + self.epsilon)


#: Optimizer adı eşlemeleri (Batch/SGD/Mini-Batch hepsi düz GD'dir; farkı batch_size yapar).
_GD_ALIASES = {"gd", "sgd", "batch_gd", "minibatch_gd", "mini_batch_gd", "gradient_descent"}


def make_optimizer(name: str, learning_rate: float, momentum: float = 0.9,
                   beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8) -> Optimizer:
    """
    Ada göre optimizer nesnesi üretir.

    Parametreler
    ------------
    name : {"gd", "sgd", "batch_gd", "minibatch_gd", "momentum", "adam"}
    learning_rate, momentum, beta1, beta2, epsilon : ilgili optimizer'ın parametreleri.
    """
    key = name.lower().replace("-", "_")
    if key in _GD_ALIASES:
        return GradientDescent(learning_rate)
    if key == "momentum":
        return MomentumOptimizer(learning_rate, momentum)
    if key == "adam":
        return AdamOptimizer(learning_rate, beta1, beta2, epsilon)
    raise ValueError(f"Bilinmeyen optimizer: {name!r}")


# =============================================================================
# 4) MLP
# =============================================================================

class MLP:
    """
    İkili sınıflandırma için çok katmanlı algılayıcı (NumPy ile sıfırdan).

    Parametreler
    ------------
    hidden_layers : Sequence[int], varsayılan (32,)
        Gizli katmanlardaki nöron sayıları; ``(64, 32)`` → iki gizli katman.
        Boş demet ``()`` verilirse model lojistik regresyona indirgenir.
    activation : {"sigmoid", "tanh", "relu", "leaky_relu"}, varsayılan "relu"
        Gizli katman aktivasyonu (çıkış her zaman sigmoid).
    init : {"random", "xavier", "he"}, varsayılan "he"
        Ağırlık başlatma yöntemi (biaslar sıfırla başlar).
    optimizer : {"gd", "momentum", "adam"}, varsayılan "adam"
        ``"gd"`` + ``batch_size=None`` → Batch GD; ``"gd"`` + ``batch_size=1`` → SGD;
        ``"gd"`` + ``1 < batch_size < n`` → Mini-Batch GD.
    learning_rate : float, varsayılan 1e-3 — öğrenme oranı η.
    batch_size : int | None, varsayılan 64 — ``None`` = tüm eğitim verisi (Batch GD).
    epochs : int, varsayılan 50 — eğitim verisi üzerinden geçiş sayısı.
    l2 : float, varsayılan 0.0 — L2 regularization katsayısı λ (``(λ/2)Σ‖W‖²``).
    momentum : float, varsayılan 0.9 — Momentum optimizer için β.
    beta1, beta2, epsilon : float — Adam parametreleri.
    leaky_alpha : float, varsayılan 0.01 — Leaky ReLU eğimi.
    random_scale : float, varsayılan 0.01 — ``init="random"`` için standart sapma.
    class_weight : None | "balanced" | dict[int, float], varsayılan None
        Örnek ağırlıkları ``s_i``. ``"balanced"`` → ``w_c = n / (2 n_c)``; dengesiz
        veride (HTRU2) azınlık sınıfın kayba katkısını artırır.
    shuffle : bool, varsayılan True — her epoch'ta örnek sırasını karıştır.
    early_stopping : bool, varsayılan False
        ``True`` ve doğrulama verisi verilmişse, doğrulama kaybı ``patience`` epoch
        iyileşmezse durur ve en iyi ağırlıklara döner.
    patience : int, varsayılan 10
    threshold : float, varsayılan 0.5 — ``predict`` için olasılık eşiği.
    random_state : int | None — başlatma ve karıştırma tohumu.
    verbose : int, varsayılan 0 — >0 ise her ``verbose`` epoch'ta bir ilerleme yazar.
    dtype : numpy dtype | None
        Hesaplama tipi. ``None`` → girdi float32 ise float32 (SMS), değilse float64.

    Öğrenilen öznitelikler
    ----------------------
    weights_, biases_ : list[np.ndarray] — katman parametreleri.
    history_ : dict[str, list] — her epoch sonunda:
        ``epoch``, ``objective`` (J), ``loss`` (BCE kısmı), ``penalty`` (L2 kısmı),
        ``val_loss`` (doğrulama BCE'si), ``time_s`` (kümülatif optimizasyon süresi),
        ``n_updates``. Epoch 0 = başlangıç (eğitim öncesi) değerleri.
    n_updates_ : int — toplam parametre güncelleme sayısı.
    diverged_ : bool — amaç fonksiyonu NaN/inf olduysa True (eğitim durdurulur).
    train_time_ : float — saf optimizasyon süresi (saniye). Yakınsama grafiği için her
        epoch sonunda yapılan amaç fonksiyonu ölçümleri bu süreye DAHİL DEĞİLDİR
        (``monitor_time_`` olarak ayrıca tutulur).
    """

    def __init__(
        self,
        hidden_layers: Sequence[int] = (32,),
        activation: str = "relu",
        init: str = "he",
        optimizer: str = "adam",
        learning_rate: float = 1e-3,
        batch_size: Optional[int] = 64,
        epochs: int = 50,
        l2: float = 0.0,
        momentum: float = 0.9,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        leaky_alpha: float = 0.01,
        random_scale: float = 0.01,
        class_weight: Optional[Union[str, Dict[int, float]]] = None,
        shuffle: bool = True,
        early_stopping: bool = False,
        patience: int = 10,
        threshold: float = 0.5,
        random_state: Optional[int] = None,
        verbose: int = 0,
        dtype: Optional[type] = None,
    ) -> None:
        if any(int(h) < 1 for h in hidden_layers):
            raise ValueError("Gizli katman nöron sayıları >= 1 olmalı.")
        if epochs < 1:
            raise ValueError("epochs >= 1 olmalı.")
        if l2 < 0:
            raise ValueError("l2 >= 0 olmalı.")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size >= 1 veya None olmalı.")
        self.hidden_layers = tuple(int(h) for h in hidden_layers)
        self.activation = activation
        self.init = init
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.momentum = momentum
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.leaky_alpha = leaky_alpha
        self.random_scale = random_scale
        self.class_weight = class_weight
        self.shuffle = shuffle
        self.early_stopping = early_stopping
        self.patience = int(patience)
        self.threshold = float(threshold)
        self.random_state = random_state
        self.verbose = int(verbose)
        self.dtype = dtype
        # Doğrulamalar erken yapılsın diye nesneler bir kez oluşturulur.
        get_activation(activation, leaky_alpha)
        make_optimizer(optimizer, learning_rate, momentum, beta1, beta2, epsilon)
        if init.lower() not in INIT_METHODS + ("glorot", "kaiming"):
            raise ValueError(f"Bilinmeyen başlatma yöntemi: {init!r}")
        self.weights_: Optional[List[np.ndarray]] = None
        self.biases_: Optional[List[np.ndarray]] = None

    # ------------------------------------------------------------ yardımcılar
    def get_params(self) -> Dict:
        """Kurucu (constructor) parametrelerini sözlük olarak döndürür."""
        keys = ("hidden_layers", "activation", "init", "optimizer", "learning_rate", "batch_size",
                "epochs", "l2", "momentum", "beta1", "beta2", "epsilon", "leaky_alpha",
                "random_scale", "class_weight", "shuffle", "early_stopping", "patience",
                "threshold", "random_state")
        return {k: getattr(self, k) for k in keys}

    @property
    def layer_sizes_(self) -> List[int]:
        """``[d, h_1, …, h_{L-1}, 1]`` — tüm katman genişlikleri."""
        self._check_fitted()
        return [self.weights_[0].shape[0]] + [W.shape[1] for W in self.weights_]

    @property
    def n_params_(self) -> int:
        """Öğrenilebilir parametre (ağırlık + bias) sayısı."""
        self._check_fitted()
        return int(sum(W.size + b.size for W, b in zip(self.weights_, self.biases_)))

    def _check_fitted(self) -> None:
        """Model başlatılmamışsa açıklayıcı hata verir."""
        if self.weights_ is None:
            raise RuntimeError("Model henüz eğitilmedi/başlatılmadı (fit veya initialize çağırın).")

    def initialize(self, n_features: int, dtype: type = np.float64) -> "MLP":
        """
        Ağırlıkları ``init`` yöntemiyle, biasları sıfırla başlatır.

        ``fit`` bunu otomatik çağırır; gradyan kontrolü gibi durumlarda elle de çağrılabilir.

        Parametreler
        ------------
        n_features : int — giriş boyutu ``d``.
        dtype : numpy dtype — parametre tipi.
        """
        self.rng_ = np.random.default_rng(self.random_state)
        self.activation_ = get_activation(self.activation, self.leaky_alpha)
        sizes = [int(n_features), *self.hidden_layers, 1]
        self.weights_, self.biases_ = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.weights_.append(initialize_weights(self.init, fan_in, fan_out, self.rng_,
                                                    self.random_scale, dtype))
            self.biases_.append(np.zeros((1, fan_out), dtype=dtype))
        self.dtype_ = dtype
        return self

    def _sample_weights(self, y01: np.ndarray) -> np.ndarray:
        """``class_weight`` ayarına göre her örneğin ağırlığını (``s_i``) döndürür."""
        if self.class_weight is None:
            return np.ones_like(y01, dtype=np.float64)
        if isinstance(self.class_weight, str):
            if self.class_weight != "balanced":
                raise ValueError("class_weight 'balanced', dict veya None olmalı.")
            cw = compute_class_weights(y01)
        else:
            cw = {int(k): float(v) for k, v in self.class_weight.items()}
        return np.where(y01 > 0, cw.get(1, 1.0), cw.get(0, 1.0)).astype(np.float64)

    # ------------------------------------------------------- ileri / geri geçiş
    def _forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Forward propagation.

        Döndürür
        --------
        Zs : list — ``[Z_1, …, Z_L]`` aktivasyon öncesi değerler.
        As : list — ``[A_0 = X, A_1, …, A_L = ŷ]`` katman çıktıları.
        """
        Zs: List[np.ndarray] = []
        As: List[np.ndarray] = [X]
        A = X
        last = len(self.weights_) - 1
        for layer, (W, b) in enumerate(zip(self.weights_, self.biases_)):
            Z = A @ W + b                                    # Z_l = A_{l-1} W_l + b_l
            A = sigmoid(Z) if layer == last else self.activation_.forward(Z)  # A_l = g(Z_l)
            Zs.append(Z)
            As.append(A)
        return Zs, As

    def _backward(self, Zs: List[np.ndarray], As: List[np.ndarray], y: np.ndarray,
                  s: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Backpropagation (zincir kuralı).

        Parametreler
        ------------
        Zs, As : ``_forward`` çıktıları.
        y : np.ndarray, şekil (m, 1) — {0, 1} hedefler.
        s : np.ndarray, şekil (m, 1) — örnek ağırlıkları.

        Döndürür
        --------
        grads_W, grads_b : list — her katman için ``∂J/∂W_l`` ve ``∂J/∂b_l``.
        """
        m = y.shape[0]
        L = len(self.weights_)
        grads_W: List[Optional[np.ndarray]] = [None] * L
        grads_b: List[Optional[np.ndarray]] = [None] * L

        # Çıkış: sigmoid + BCE → δ_L = s ⊙ (ŷ − y) / m
        delta = s * (As[-1] - y) / m
        for layer in range(L - 1, -1, -1):
            A_prev = As[layer]                                         # A_{l-1}
            grads_W[layer] = A_prev.T @ delta + self.l2 * self.weights_[layer]   # A_{l-1}ᵀ δ_l + λW_l
            grads_b[layer] = delta.sum(axis=0, keepdims=True)                    # Σ_i δ_l
            if layer > 0:
                dA = delta @ self.weights_[layer].T                    # ∂J/∂A_{l-1} = δ_l W_lᵀ
                delta = dA * self.activation_.derivative(Zs[layer - 1], As[layer])  # ⊙ g'(Z_{l-1})
        return grads_W, grads_b

    def _logits(self, X: np.ndarray, chunk: int = 8192) -> np.ndarray:
        """Çıkış logitlerini ``Z_L`` (şekil (n,)) parça parça hesaplar (bellek dostu)."""
        self._check_fitted()
        X = np.asarray(X, dtype=self.dtype_)
        out = np.empty(X.shape[0], dtype=np.float64)
        last = len(self.weights_) - 1
        for start in range(0, X.shape[0], chunk):
            A = X[start:start + chunk]
            for layer, (W, b) in enumerate(zip(self.weights_, self.biases_)):
                Z = A @ W + b
                A = Z if layer == last else self.activation_.forward(Z)
            out[start:start + chunk] = A.ravel()
        return out

    def objective_terms(self, X: np.ndarray, y: np.ndarray,
                        sample_weight: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
        """
        Amaç fonksiyonunu ve bileşenlerini hesaplar.

        Döndürür
        --------
        (J, loss, penalty) : ``J = loss + penalty``;
            ``loss = (1/n) Σ s_i ℓ_i`` (BCE), ``penalty = (λ/2) Σ ‖W_l‖²``.
        """
        z = self._logits(X)
        y01 = to_binary_labels(y).astype(np.float64).ravel()
        bce = np.logaddexp(0.0, z) - y01 * z                       # ℓ = log(1+e^z) − y z
        loss = float(np.mean(bce if sample_weight is None else np.ravel(sample_weight) * bce))
        penalty = 0.5 * self.l2 * float(sum(np.sum(W.astype(np.float64) ** 2) for W in self.weights_))
        return loss + penalty, loss, penalty

    # ------------------------------------------------------------------- eğitim
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> "MLP":
        """
        Modeli eğitir.

        Parametreler
        ------------
        X : np.ndarray, şekil (n, d) — eğitim özellikleri.
        y : np.ndarray, şekil (n,) — {0,1} veya {-1,+1} etiketler.
        X_val, y_val : doğrulama verisi (isteğe bağlı) — her epoch'ta doğrulama kaybı
            kaydedilir; ``early_stopping=True`` ise durdurma ölçütü olarak kullanılır.

        Döndürür
        --------
        self
        """
        X = np.asarray(X)
        dtype = self.dtype or (np.float32 if X.dtype == np.float32 else np.float64)
        X = X.astype(dtype, copy=False)
        y01 = to_binary_labels(y)
        n, d = X.shape
        if n != len(y01):
            raise ValueError("X ve y aynı sayıda örnek içermeli.")

        self.initialize(d, dtype)
        s = self._sample_weights(y01)
        # Mini-batch üretecine tek matris verilsin diye [y | s] birleştirilir.
        YS = np.column_stack([y01, s]).astype(dtype)
        opt = make_optimizer(self.optimizer, self.learning_rate, self.momentum,
                             self.beta1, self.beta2, self.epsilon)
        params = self.weights_ + self.biases_          # aynı dizi nesneleri → yerinde güncelleme

        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            X_val = np.asarray(X_val, dtype=dtype)
        batch = n if self.batch_size is None else min(int(self.batch_size), n)

        self.history_: Dict[str, List[float]] = {k: [] for k in (
            "epoch", "objective", "loss", "penalty", "val_loss", "time_s", "n_updates")}
        self.n_updates_ = 0
        self.diverged_ = False
        best_val, best_params, wait = np.inf, None, 0
        self.monitor_time_ = 0.0
        start = time.perf_counter()

        def record(epoch: int) -> float:
            """Epoch sonu değerlerini ``history_``'ye ekler; J'yi döndürür (süresi eğitime sayılmaz)."""
            t_in = time.perf_counter()
            elapsed = t_in - start - self.monitor_time_          # şu ana kadarki saf optimizasyon süresi
            J, loss, pen = self.objective_terms(X, y01, s)
            vl = self.objective_terms(X_val, y_val)[1] if has_val else float("nan")
            for key, val in (("epoch", epoch), ("objective", J), ("loss", loss), ("penalty", pen),
                             ("val_loss", vl), ("time_s", elapsed), ("n_updates", self.n_updates_)):
                self.history_[key].append(val)
            self.monitor_time_ += time.perf_counter() - t_in
            return J

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            record(0)
            for epoch in range(1, self.epochs + 1):
                if batch >= n:   # Batch GD: kopyalamadan tüm veri
                    batches = ((X, YS),)
                else:
                    batches = iterate_minibatches(X, YS, batch, shuffle=self.shuffle, rng=self.rng_)
                for Xb, YSb in batches:
                    yb, sb = YSb[:, :1], YSb[:, 1:]
                    Zs, As = self._forward(Xb)                       # 1) forward
                    gW, gb = self._backward(Zs, As, yb, sb)          # 3-5) backward + gradyanlar
                    opt.step(params, gW + gb)                        # 6) güncelleme
                    self.n_updates_ += 1

                J = record(epoch)                                    # 2) amaç fonksiyonu
                if not np.isfinite(J):
                    self.diverged_ = True
                    warnings.warn(f"MLP ıraksadı (epoch {epoch}, J = {J}); eğitim durduruldu. "
                                  "Öğrenme oranını düşürmeyi deneyin.", RuntimeWarning)
                    break
                if self.verbose and epoch % self.verbose == 0:
                    vtxt = f" | val_loss {self.history_['val_loss'][-1]:.5f}" if has_val else ""
                    print(f"epoch {epoch:4d} | J {J:.5f}{vtxt}")
                if self.early_stopping and has_val:
                    vl = self.history_["val_loss"][-1]
                    if vl < best_val - 1e-6:
                        best_val, wait = vl, 0
                        best_params = [p.copy() for p in params]
                    else:
                        wait += 1
                        if wait >= self.patience:
                            for p, bp in zip(params, best_params):
                                p[...] = bp
                            break
        self.train_time_ = time.perf_counter() - start - self.monitor_time_
        return self

    # ------------------------------------------------------------------ tahmin
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Çıkış logiti ``z = Z_L`` (şekil (n,)); ``σ(z)`` pozitif sınıf olasılığıdır."""
        return self._logits(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Sınıf olasılıkları, şekil (n, 2): ``[P(y=0), P(y=1)]``."""
        p1 = sigmoid(self._logits(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """``P(y=1|x) >= threshold`` ise 1, değilse 0 (şekil (n,), int64)."""
        with np.errstate(invalid="ignore"):
            return (sigmoid(self._logits(X)) >= self.threshold).astype(np.int64)

    def summary(self) -> str:
        """Mimariyi ve parametre sayısını okunaklı metin olarak döndürür."""
        self._check_fitted()
        arch = " → ".join(map(str, self.layer_sizes_))
        return (f"MLP [{arch}] | aktivasyon={self.activation} | init={self.init} | "
                f"optimizer={self.optimizer} (η={self.learning_rate}, batch={self.batch_size}) | "
                f"λ={self.l2} | parametre={self.n_params_}")

    def __repr__(self) -> str:
        return (f"MLP(hidden_layers={self.hidden_layers}, activation={self.activation!r}, "
                f"init={self.init!r}, optimizer={self.optimizer!r}, learning_rate={self.learning_rate}, "
                f"batch_size={self.batch_size}, epochs={self.epochs}, l2={self.l2})")


# =============================================================================
# 5) Gradyan kontrolü (backprop doğrulaması)
# =============================================================================

def gradient_check(model: MLP, X: np.ndarray, y: np.ndarray, epsilon: float = 1e-6,
                   n_checks: int = 10, seed: int = 0) -> Dict[str, float]:
    """
    Backprop ile bulunan analitik gradyanı sonlu farklarla karşılaştırır.

    Her katmanın W ve b dizilerinden rastgele ``n_checks`` eleman seçilir ve::

        sayısal ≈ [J(θ + ε) − J(θ − ε)] / (2ε)
        göreli hata = |sayısal − analitik| / (|sayısal| + |analitik|)

    hesaplanır. Doğru bir uygulamada göreli hata tipik olarak < 1e-6 olur
    (ReLU'nun kırılma noktasına çok yakın düşen elemanlarda biraz daha büyük
    olabilir). Hesap float64'te yapılır.

    Parametreler
    ------------
    model : MLP — ``initialize(d, np.float64)`` çağrılmış (veya eğitilmiş) model.
    X : np.ndarray, şekil (n, d) — küçük bir örnek kümesi yeterlidir (örn. 20 satır).
    y : np.ndarray — etiketler.
    epsilon : float — sonlu fark adımı.
    n_checks : int — katman/parametre başına kontrol edilecek eleman sayısı.
    seed : int — eleman seçimi için tohum.

    Döndürür
    --------
    dict : ``max_relative_error``, ``mean_relative_error``, ``n_checked``.
    """
    model._check_fitted()
    X = np.asarray(X, dtype=np.float64)
    y01 = to_binary_labels(y).astype(np.float64)
    s = model._sample_weights(y01)
    Zs, As = model._forward(X)
    gW, gb = model._backward(Zs, As, y01.reshape(-1, 1), s.reshape(-1, 1))

    rng = np.random.default_rng(seed)
    errors: List[float] = []
    for params, grads in ((model.weights_, gW), (model.biases_, gb)):
        for P, G in zip(params, grads):
            flat_idx = rng.choice(P.size, size=min(n_checks, P.size), replace=False)
            for fi in flat_idx:
                idx = np.unravel_index(fi, P.shape)
                original = P[idx]
                P[idx] = original + epsilon
                j_plus = model.objective_terms(X, y01, s)[0]
                P[idx] = original - epsilon
                j_minus = model.objective_terms(X, y01, s)[0]
                P[idx] = original
                numeric = (j_plus - j_minus) / (2.0 * epsilon)
                analytic = float(G[idx])
                denom = max(abs(numeric) + abs(analytic), 1e-12)
                errors.append(abs(numeric - analytic) / denom)
    return {
        "max_relative_error": float(np.max(errors)),
        "mean_relative_error": float(np.mean(errors)),
        "n_checked": len(errors),
    }
