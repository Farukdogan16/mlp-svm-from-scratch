# -*- coding: utf-8 -*-
"""
experiments.py
==============

Şartnamedeki bütün deneyleri koşturur; her deney için tabloları, grafikleri ve
eğitim geçmişlerini kaydeder, sonunda tek bir özet rapor (``summary.md``) üretir.

Kullanım (proje kök klasöründen)
--------------------------------
::

    python -m src.experiments                    # tüm deneyler → results/
    python -m src.experiments --quick            # hızlı duman testi → results_quick/
    python -m src.experiments --only mlp_activation peg_lambda final
    python -m src.experiments --list             # deney adlarını listele
    python -m src.experiments --only peg_lambda --resume   # önceki koşunun üstüne ekle

Çıktılar
--------
::

    <çıktı>/tables/<deney>.csv     tüm sütunlar (tam hassasiyet)
    <çıktı>/tables/<deney>.md      rapora konacak özet tablo
    <çıktı>/figures/<deney>_*.png  yakınsama, metrik, ROC/PR, karışıklık matrisi grafikleri
    <çıktı>/logs/<deney>.json      eğitim geçmişleri (grafikleri yeniden çizmek için)
    <çıktı>/logs/_runner_state.json  parça parça çalıştırma (--resume) için ara durum
    <çıktı>/summary.md             tüm sonuçların derlendiği rapor taslağı

Metodoloji
----------
* **Bölme:** katmanlı %70 eğitim / %10 doğrulama / %20 test (``data_utils``).
* **Tek değişken ilkesi:** her taramada (sweep) yalnızca incelenen hiperparametre
  değişir; diğerleri veri setine özgü **temel ayarda** (baseline) sabit kalır.
* **Raporlanan metrikler:** her satırda TEST bölümünde Accuracy, Precision, Recall,
  F1, ROC-AUC, PR-AUC, karışıklık matrisi, eğitim ve tahmin süresi.
* **Seçim:** final karşılaştırmada her (model, veri seti) için en iyi yapılandırma
  DOĞRULAMA F1'ine göre seçilir (test verisi seçimde kullanılmaz), ardından farklı
  tohumlarla yeniden eğitilip testte ortalama ± standart sapma raporlanır.
* **Yakınsama:** her algoritma kendi amaç fonksiyonuyla izlenir —
  MLP: ``J(W) = BCE + (λ/2)Σ‖W‖²``; Pegasos: ``f(w) = (λ/2)‖w‖² + hinge``.
* **Eğitim süresi:** saf optimizasyon süresidir; grafik için yapılan amaç fonksiyonu
  ölçümleri dahil değildir.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # ekransız ortamlarda da çalışsın; metrics içe aktarılmadan önce olmalı
import matplotlib.pyplot as plt  # noqa: E402

from .data_utils import PROJECT_ROOT, DatasetSplits, load_all_datasets  # noqa: E402
from .metrics import (  # noqa: E402
    CATEGORICAL_COLORS, RESULTS_DIR, add_legend, confusion_matrix_2x2, dataframe_to_markdown,
    evaluate_model, plot_confusion_matrices, plot_convergence, plot_hyperparam_effect,
    plot_metric_bars, plot_pr_curves, plot_roc_curves, plot_time_comparison, save_figure,
    style_axes,
)
from .mlp import MLP  # noqa: E402
from .pegasos_svm import PegasosSVM  # noqa: E402

# =============================================================================
# 1) Deney ayarları
# =============================================================================

#: MLP taramaları HTRU2 ve SMS-TFIDF üzerinde yapılır (SMS-BoW final ve gösterim
#: karşılaştırmasında yer alır). Pegasos taramaları üç gösterimde de yapılır
#: (şartname: Pegasos için BoW ve TF-IDF karşılaştırması).
MLP_DATASETS: Tuple[str, ...] = ("HTRU2", "SMS-TFIDF")
PEG_DATASETS: Tuple[str, ...] = ("HTRU2", "SMS-BoW", "SMS-TFIDF")
ALL_DATASETS: Tuple[str, ...] = ("HTRU2", "SMS-BoW", "SMS-TFIDF")

#: Grafiklerde modele sabit renk (aynı model her grafikte aynı renkte görünür).
MODEL_COLORS: Dict[str, str] = {"MLP": CATEGORICAL_COLORS[0], "Pegasos": CATEGORICAL_COLORS[1]}

#: Düz (mini-batch) gradyan inişi için veri setine göre temel öğrenme oranı.
#: TF-IDF satırları birim normlu ve seyrek olduğundan daha büyük adım gerekir.
GD_LR: Dict[str, float] = {"HTRU2": 0.05, "SMS-BoW": 0.05, "SMS-TFIDF": 0.2}

#: MLP temel ayarları (taramalarda değişmeyen değerler).
MLP_BASELINE: Dict[str, Dict] = {
    "HTRU2": dict(hidden_layers=(16, 8), activation="relu", init="he", optimizer="adam",
                  learning_rate=1e-3, batch_size=64, epochs=40, l2=1e-4),
    "SMS-BoW": dict(hidden_layers=(32,), activation="relu", init="he", optimizer="adam",
                    learning_rate=1e-3, batch_size=64, epochs=20, l2=1e-4),
    "SMS-TFIDF": dict(hidden_layers=(32,), activation="relu", init="he", optimizer="adam",
                      learning_rate=1e-3, batch_size=64, epochs=20, l2=1e-4),
}

#: Pegasos temel ayarları (makaledeki temel sürüm: k = 1, η_t = 1/(λt), projeksiyon açık).
PEG_BASELINE: Dict[str, Dict] = {
    "HTRU2": dict(lam=1e-4, batch_size=1, epochs=10, projection=True),
    "SMS-BoW": dict(lam=1e-4, batch_size=1, epochs=20, projection=True),
    "SMS-TFIDF": dict(lam=1e-4, batch_size=1, epochs=20, projection=True),
}

#: Yakınsama grafikleri için model bazında eksen bilgileri.
MODEL_PLOT_INFO: Dict[str, Dict] = {
    "MLP": dict(xkey="epoch", ykey="objective", xlabel="Epoch",
                ylabel="J(W) = BCE + (λ/2)·Σ‖W‖²", logx=False),
    "Pegasos": dict(xkey="epoch", ykey="objective", xlabel="Epoch (t·k / n, log ölçek)",
                    ylabel="f(w) = (λ/2)‖w‖² + hinge", logx=True),
}

#: Rapor tablolarında gösterilecek metrik sütunları.
MD_METRICS: List[str] = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "cm",
                         "train_time_s", "predict_time_s", "val_f1"]

Override = Union[Dict, Callable[[str], Dict]]


# =============================================================================
# 2) Küçük yardımcılar
# =============================================================================

def _slug(text: str) -> str:
    """Dosya adı için güvenli kısa ad: ``"SMS-TFIDF"`` → ``"sms_tfidf"``."""
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def _param_value(value):
    """Tabloya yazılacak parametre değeri (demetler ``32-16`` biçiminde)."""
    if isinstance(value, (tuple, list)):
        return "-".join(map(str, value)) if value else "yok"
    return "None" if value is None else value


def _xy(history: Dict[str, List[float]], xkey: str, ykey: str,
        positive_x: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Geçmişten (x, y) dizilerini alır; sonlu olmayan (ve istenirse x ≤ 0) noktaları atar."""
    x = np.asarray(history[xkey], dtype=float)
    y = np.asarray(history[ykey], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if positive_x:
        mask &= x > 0
    return x[mask], y[mask]


def _cm_text(row: Dict) -> str:
    """Karışıklık matrisini tek hücrelik metne çevirir: ``TN/FP/FN/TP``."""
    return f"{int(row['tn'])}/{int(row['fp'])}/{int(row['fn'])}/{int(row['tp'])}"


def _cpu_model() -> str:
    """Linux'ta /proc/cpuinfo'dan işlemci modelini okur (bulunamazsa 'bilinmiyor')."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "bilinmiyor"


def _to_jsonable(obj):
    """NumPy tiplerini JSON'a yazılabilir Python tiplerine çevirir."""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


# =============================================================================
# 3) Deney çalıştırıcı
# =============================================================================

class ExperimentRunner:
    """
    Deneyleri koşturan, sonuçları biriktiren ve dosyalara yazan sınıf.

    Parametreler
    ------------
    datasets : dict[str, DatasetSplits] — ``load_all_datasets()`` çıktısı.
    out_dir : Path — çıktı kök klasörü.
    seed : int — taramalarda kullanılan tohum.
    quick : bool — True ise epoch/iterasyon sayıları küçültülür (duman testi).
    final_seeds : Sequence[int] — final karşılaştırmadaki tohumlar (quick modda yalnızca ``seed``).
    """

    def __init__(self, datasets: Dict[str, DatasetSplits], out_dir: Path, seed: int = 42,
                 quick: bool = False, final_seeds: Sequence[int] = (42, 43, 44)) -> None:
        self.datasets = datasets
        self.out_dir = Path(out_dir)
        self.fig_dir = self.out_dir / "figures"
        self.tab_dir = self.out_dir / "tables"
        self.log_dir = self.out_dir / "logs"
        for folder in (self.fig_dir, self.tab_dir, self.log_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.quick = quick
        self.final_seeds = (seed,) if quick else tuple(final_seeds)
        self.candidates: List[Dict] = []           # final seçim için tüm tarama sonuçları
        self.sweep_tables: Dict[str, pd.DataFrame] = {}
        self.sections: List[Dict] = []             # summary.md bölümleri
        self.final_section: Optional[Dict] = None
        self.dataset_md: str = ""
        self.started = time.perf_counter()
        self.elapsed_before = 0.0                  # --resume ile önceki parçalarda geçen süre
        self.state_path = self.log_dir / "_runner_state.json"

    # ------------------------------------------------------- ara durum (--resume)
    def reset_experiment(self, name: str) -> None:
        """Bir deney yeniden koşulacaksa önceki sonuçlarını (aday, bölüm, tablo) bellekten siler."""
        self.candidates = [c for c in self.candidates if c["experiment"] != name]
        self.sections = [s for s in self.sections if s["name"] != name]
        self.sweep_tables.pop(name, None)
        if name == "final":
            self.final_section = None

    def save_state(self) -> None:
        """Adayları, rapor bölümlerini ve geçen süreyi JSON'a yazar (parça parça çalıştırma için)."""
        state = {
            "seed": self.seed, "quick": self.quick,
            "elapsed_s": self.elapsed_before + (time.perf_counter() - self.started),
            "candidates": self.candidates, "sections": self.sections,
            "final_section": self.final_section, "sweeps": list(self.sweep_tables),
        }
        self.state_path.write_text(json.dumps(_to_jsonable(state)), encoding="utf-8")

    def load_state(self) -> bool:
        """
        Önceki parçanın durumunu yükler. Tarama tabloları ``tables/<deney>.csv``
        dosyalarından yeniden okunur. Durum dosyası yoksa ``False`` döner.
        """
        if not self.state_path.is_file():
            return False
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if state.get("seed") != self.seed or bool(state.get("quick")) != self.quick:
            raise SystemExit("Kayıtlı durum farklı bir tohum/mod ile üretilmiş; --resume olmadan baştan başlatın.")
        self.candidates = state["candidates"]
        for cand in self.candidates:  # JSON listeleri demete geri çevir
            if isinstance(cand["params"].get("hidden_layers"), list):
                cand["params"]["hidden_layers"] = tuple(cand["params"]["hidden_layers"])
        self.sections = state["sections"]
        self.final_section = state.get("final_section")
        self.elapsed_before = float(state.get("elapsed_s", 0.0))
        for name in state.get("sweeps", []):
            path = self.tab_dir / f"{name}.csv"
            if path.is_file():
                self.sweep_tables[name] = pd.read_csv(path)
        return True

    # ------------------------------------------------------- parametre hazırlama
    def params_for(self, model: str, ds: str, override: Override, scale: bool = True) -> Dict:
        """Temel ayar + deneye özgü değişiklik (+ quick modda küçültme)."""
        base = dict((MLP_BASELINE if model == "MLP" else PEG_BASELINE)[ds])
        extra = override(ds) if callable(override) else dict(override)
        params = {**base, **extra}
        return self._quick_scale(model, params) if (self.quick and scale) else params

    @staticmethod
    def _quick_scale(model: str, params: Dict) -> Dict:
        """Quick modda epoch/iterasyon sayılarını küçültür."""
        p = dict(params)
        if model == "MLP":
            p["epochs"] = 1 if p.get("batch_size") == 1 else max(2, math.ceil(p["epochs"] / 8))
        elif p.get("max_iter") is not None:
            p["max_iter"] = min(int(p["max_iter"]), 20_000)
        else:
            p["epochs"] = max(1, math.ceil(p["epochs"] / 5))
        return p

    # ------------------------------------------------------------ tek eğitim
    def train_eval(self, model: str, ds: str, params: Dict, seed: int) -> Dict:
        """
        Bir modeli eğitip doğrulama ve test bölümlerinde değerlendirir.

        Döndürür
        --------
        dict : ``model`` (eğitilmiş nesne), ``test`` / ``val`` (metrik sözlükleri),
        ``y_pred`` / ``y_score`` (test tahminleri), ``history``, ``extras``, ``params``.
        """
        data = self.datasets[ds]
        est = MLP(random_state=seed, **params) if model == "MLP" else PegasosSVM(random_state=seed, **params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # ıraksama uyarıları tabloda "diverged" olarak görünür
            est.fit(data.X_train, data.y_train, X_val=data.X_val, y_val=data.y_val)
            test_m, y_pred, y_score = evaluate_model(est, data.X_test, data.y_test, train_time=est.train_time_)
            val_m = evaluate_model(est, data.X_val, data.y_val)[0] if data.has_validation else {}
        if model == "MLP":
            extras = {"final_objective": est.history_["objective"][-1], "n_params": est.n_params_,
                      "n_updates": est.n_updates_, "diverged": est.diverged_}
        else:
            extras = {"final_objective": est.final_objective_, "iterations": est.n_iter_,
                      "w_norm": float(np.linalg.norm(est.w_)), "n_projections": est.n_projections_}
        return dict(model=est, test=test_m, val=val_m, y_pred=y_pred, y_score=y_score,
                    history=est.history_, extras=extras, params=params)

    def _row(self, name: str, model: str, ds: str, label: str, res: Dict,
             param_cols: Sequence[str]) -> Dict:
        """Bir eğitim sonucunu tablo satırına çevirir ve final adayı olarak kaydeder."""
        row = {"experiment": name, "model": model, "dataset": ds, "config": label}
        row.update({c: _param_value(res["params"].get(c)) for c in param_cols})
        row.update(res["test"])
        row["cm"] = _cm_text(res["test"])
        row["val_f1"] = res["val"].get("f1", float("nan"))
        row["val_pr_auc"] = res["val"].get("pr_auc", float("nan"))
        row.update(res["extras"])
        if not res["extras"].get("diverged", False):
            self.candidates.append(dict(model=model, dataset=ds, experiment=name, config=label,
                                        val_f1=row["val_f1"], train_time_s=row["train_time_s"],
                                        params=dict(res["params"])))
        t, v = res["test"], res["val"]
        print(f"   {ds:<9} {label:<28} F1 val={v.get('f1', float('nan')):.3f} "
              f"test={t['f1']:.3f} | recall={t['recall']:.3f} | PR-AUC={t['pr_auc']:.3f} | "
              f"{t['train_time_s']:.2f} s", flush=True)
        return row

    # ------------------------------------------------------------ tarama
    def sweep(self, name: str, title: str, model: str, datasets: Sequence[str],
              configs: Sequence[Tuple[str, Override]], description: str = "",
              param_cols: Sequence[str] = (), metric_plot: str = "bars",
              line_param: Optional[str] = None, line_label: Optional[str] = None,
              line_logx: bool = False, line_metrics: Sequence[str] = ("f1", "pr_auc"),
              line_group: str = "dataset", convergence: bool = True,
              conv_color_mode: str = "categorical", scale: bool = True,
              row_hook: Optional[Callable[[Dict, Dict], None]] = None):
        """
        Tek hiperparametre taraması: ``datasets × configs`` eğitimini yapar,
        tabloyu/geçmişi kaydeder ve grafikleri çizer.

        Parametreler
        ------------
        name : str — dosya adlarında kullanılan deney kimliği.
        title : str — grafik ve rapor başlığı.
        model : {"MLP", "Pegasos"}
        datasets : Sequence[str]
        configs : list[(etiket, değişiklik)] — değişiklik sözlük ya da ``ds → sözlük`` fonksiyonu.
        description : str — rapordaki açıklama paragrafı.
        param_cols : Sequence[str] — CSV'ye ayrı sütun olarak yazılacak parametreler.
        metric_plot : {"bars", "line", "none"} — kategorik → çubuk, sayısal → çizgi grafiği.
        line_param, line_label, line_logx, line_metrics, line_group : çizgi grafiği ayarları.
        convergence : bool — yakınsama grafiği çizilsin mi.
        conv_color_mode : {"categorical", "sequential"} — sıralı değerler için "sequential".
        scale : bool — quick modda epoch küçültme uygulansın mı.
        row_hook : callable(row, params) | None — satıra ek sütun eklemek için.

        Döndürür
        --------
        (df, histories) : sonuç tablosu ve ``{veri seti: {etiket: geçmiş}}``.
        """
        rows: List[Dict] = []
        histories: Dict[str, Dict[str, Dict]] = {}
        for ds in datasets:
            histories[ds] = {}
            for label, override in configs:
                params = self.params_for(model, ds, override, scale)
                res = self.train_eval(model, ds, params, self.seed)
                row = self._row(name, model, ds, label, res, param_cols)
                if row_hook is not None:
                    row_hook(row, params)
                rows.append(row)
                histories[ds][label] = res["history"]
        df = pd.DataFrame(rows)
        self.sweep_tables[name] = df
        md = self.save_tables(name, df)
        self.save_histories(name, histories)

        figures: List[str] = []
        if convergence:
            figures += self.plot_convergence_set(name, title, model, histories, conv_color_mode)
        if metric_plot == "bars":
            figures += self.plot_bars_set(name, title, df)
        elif metric_plot == "line":
            figures += self.plot_line_set(name, title, df, line_param, line_label, line_logx,
                                          line_metrics, line_group)
        self.sections.append(dict(name=name, title=title, description=description, table=md,
                                  figures=figures))
        return df, histories

    # ------------------------------------------------------------ kayıt
    def save_tables(self, name: str, df: pd.DataFrame, extra_cols: Sequence[str] = ()) -> str:
        """Tam tabloyu CSV, rapor tablosunu Markdown olarak kaydeder; Markdown metnini döndürür."""
        df.to_csv(self.tab_dir / f"{name}.csv", index=False, encoding="utf-8")
        cols = ["dataset", "config"] + [c for c in MD_METRICS if c in df.columns]
        model_extra = [c for c in ("final_objective", "w_norm", "n_params", "diverged") if c in df.columns]
        cols += [c for c in list(extra_cols) + model_extra if c in df.columns and c not in cols]
        md_df = df[cols].rename(columns={"cm": "CM (TN/FP/FN/TP)"})
        md = dataframe_to_markdown(md_df)
        (self.tab_dir / f"{name}.md").write_text(md + "\n", encoding="utf-8")
        return md

    def save_histories(self, name: str, histories: Dict) -> None:
        """Eğitim geçmişlerini JSON olarak kaydeder."""
        path = self.log_dir / f"{name}.json"
        path.write_text(json.dumps(_to_jsonable(histories)), encoding="utf-8")

    def _fig_path(self, *parts: str) -> Path:
        """``figures/<parça1>_<parça2>….png`` yolunu üretir."""
        return self.fig_dir / ("_".join(_slug(p) for p in parts) + ".png")

    # ------------------------------------------------------------ grafikler
    def plot_convergence_set(self, name: str, title: str, model: str,
                             histories: Dict[str, Dict[str, Dict]],
                             color_mode: str = "categorical") -> List[str]:
        """Her veri seti için amaç fonksiyonu – epoch grafiği çizer."""
        info = MODEL_PLOT_INFO[model]
        paths = []
        for ds, by_label in histories.items():
            series, xs = {}, {}
            for label, hist in by_label.items():
                xs[label], series[label] = _xy(hist, info["xkey"], info["ykey"], positive_x=info["logx"])
            path = self._fig_path(name, ds, "convergence")
            plot_convergence(series, title=f"{title} — {ds}", xlabel=info["xlabel"],
                             ylabel=info["ylabel"], logy=True, logx=info["logx"],
                             color_mode=color_mode, x_values=xs, save_path=path)
            paths.append(path.name)
        return paths

    def plot_bars_set(self, name: str, title: str, df: pd.DataFrame,
                      category: str = "config",
                      metrics: Sequence[str] = ("precision", "recall", "f1", "pr_auc")) -> List[str]:
        """Her veri seti için yapılandırmalara göre metrik çubuk grafiği çizer (test)."""
        paths = []
        for ds, sub in df.groupby("dataset", sort=False):
            path = self._fig_path(name, ds, "metrics")
            plot_metric_bars(sub.rename(columns={category: "Yapılandırma"}), "Yapılandırma",
                             metrics=metrics, title=f"{title} — {ds} (test)", save_path=path)
            paths.append(path.name)
        return paths

    def plot_line_set(self, name: str, title: str, df: pd.DataFrame, param: str,
                      label: Optional[str], logx: bool, metrics: Sequence[str],
                      group: str = "dataset") -> List[str]:
        """Sayısal hiperparametre → metrik çizgi grafikleri (veri seti başına bir çizgi)."""
        names = {"f1": "F1 (test)", "pr_auc": "PR-AUC (test)", "recall": "Recall (test)",
                 "train_time_s": "Eğitim süresi (s, log ölçek)",
                 "final_objective": "Son amaç fonksiyonu değeri (log ölçek)",
                 "roc_auc": "ROC-AUC (test)"}
        paths = []
        for metric in metrics:
            path = self._fig_path(name, metric)
            plot_hyperparam_effect(df, param, metric, group_col=group, logx=logx,
                                   logy=metric in ("final_objective", "train_time_s"),
                                   title=f"{title}: {names.get(metric, metric)}",
                                   xlabel=label or param, ylabel=names.get(metric, metric),
                                   save_path=path)
            paths.append(path.name)
        return paths

    def plot_series(self, name: str, suffix: str, series: Dict[str, Tuple[np.ndarray, np.ndarray]],
                    title: str, xlabel: str, ylabel: str, logx: bool = True, logy: bool = True,
                    color_mode: str = "categorical") -> str:
        """Hazır (x, y) serilerinden tek bir çizgi grafiği çizer (η_t, ‖w‖, süre vb.)."""
        path = self._fig_path(name, suffix)
        plot_convergence({k: v[1] for k, v in series.items()}, title=title, xlabel=xlabel,
                         ylabel=ylabel, logx=logx, logy=logy, color_mode=color_mode,
                         x_values={k: v[0] for k, v in series.items()}, save_path=path)
        return path.name

    # ------------------------------------------------------------ final seçim
    def best_candidate(self, model: str, ds: str) -> Dict:
        """
        (model, veri seti) için doğrulama F1'i en yüksek yapılandırmayı döndürür.

        Eşitlikte daha kısa eğitim süresi tercih edilir. Hiç tarama yapılmadıysa
        temel ayar (baseline) kullanılır.
        """
        pool = [c for c in self.candidates
                if c["model"] == model and c["dataset"] == ds and np.isfinite(c["val_f1"])]
        if not pool:
            return dict(experiment="baseline", config="temel ayar",
                        params=self.params_for(model, ds, {}), val_f1=float("nan"))
        return sorted(pool, key=lambda c: (-c["val_f1"], c["train_time_s"]))[0]

    # ------------------------------------------------------------ rapor
    def write_dataset_overview(self) -> None:
        """Veri setlerinin bölüm bazında özetini tablo olarak kaydeder."""
        summary = pd.concat([d.summary() for d in self.datasets.values()], ignore_index=True)
        summary.to_csv(self.tab_dir / "datasets.csv", index=False)
        self.dataset_md = dataframe_to_markdown(summary, float_format="{:.4f}")
        (self.tab_dir / "datasets.md").write_text(self.dataset_md + "\n", encoding="utf-8")

    def write_sensitivity(self) -> Optional[str]:
        """
        Hiperparametre duyarlılık tablosu: her tarama ve veri seti için doğrulama
        F1'ine göre en iyi/en kötü yapılandırma ve test F1 / PR-AUC aralığı.
        Aralık ne kadar genişse o hiperparametre o kadar etkilidir.
        """
        rows = []
        for name, df in self.sweep_tables.items():
            if df["model"].nunique() > 1:      # model karşılaştırması bir hiperparametre taraması değildir
                continue
            for ds, sub in df.groupby("dataset", sort=False):
                valid = sub[np.isfinite(sub["val_f1"])]
                if valid.empty:
                    continue
                best = valid.loc[valid["val_f1"].idxmax()]
                worst = valid.loc[valid["val_f1"].idxmin()]
                rows.append({
                    "experiment": name, "model": sub["model"].iloc[0], "dataset": ds,
                    "n_configs": len(sub), "best_config (val F1)": best["config"],
                    "worst_config (val F1)": worst["config"],
                    "f1_test_best": float(best["f1"]),
                    "f1_test_range": float(sub["f1"].max() - sub["f1"].min()),
                    "pr_auc_test_range": float(sub["pr_auc"].max() - sub["pr_auc"].min()),
                })
        if not rows:
            return None
        table = pd.DataFrame(rows).sort_values("f1_test_range", ascending=False)
        table.to_csv(self.tab_dir / "hyperparameter_sensitivity.csv", index=False)
        md = dataframe_to_markdown(table)
        (self.tab_dir / "hyperparameter_sensitivity.md").write_text(md + "\n", encoding="utf-8")
        return md

    def write_summary(self, sensitivity_md: Optional[str]) -> Path:
        """Tüm bölümleri ``summary.md`` dosyasında birleştirir."""
        elapsed = self.elapsed_before + (time.perf_counter() - self.started)
        lines = [
            "# Deney Sonuçları — NumPy MLP vs Pegasos SVM", "",
            f"- Tarih: {datetime.now():%Y-%m-%d %H:%M}",
            f"- Mod: {'HIZLI (duman testi — sonuçlar rapor için değildir)' if self.quick else 'tam'}",
            f"- Tarama tohumu: {self.seed} · final tohumları: {', '.join(map(str, self.final_seeds))}",
            f"- Toplam süre: {elapsed / 60:.1f} dk",
            f"- Ortam: Python {platform.python_version()}, NumPy {np.__version__}, "
            f"{platform.system()} {platform.machine()}, {os.cpu_count()} çekirdek",
            f"- İşlemci: {_cpu_model() if platform.system() == 'Linux' else (platform.processor() or 'bilinmiyor')}", "",
            "## Yöntem notları", "",
            "- Bölme: katmanlı %70 eğitim / %10 doğrulama / %20 test. Ölçekleyici ve vektörleştirici "
            "yalnızca eğitim bölümüne fit edildi.",
            "- Taramalarda yalnızca incelenen hiperparametre değişir; diğerleri temel ayardadır.",
            "- Tablolardaki metrikler TEST bölümüne aittir; `val_f1` yalnızca seçim içindir.",
            "- Final karşılaştırmada yapılandırma doğrulama F1'ine göre seçildi ve "
            f"{len(self.final_seeds)} tohumla yeniden eğitildi (ortalama ± std).",
            "- PR-AUC = Average Precision. CM sütunu = TN/FP/FN/TP.",
            "- Eğitim süresi saf optimizasyon süresidir (yakınsama ölçümleri hariç).",
            "- Amaç fonksiyonları: MLP `J(W) = BCE + (λ/2)Σ‖W‖²`, Pegasos `f(w) = (λ/2)‖w‖² + hinge`.", "",
            "## Veri setleri", "", self.dataset_md, "",
        ]
        if self.final_section:
            lines += self._section_md(self.final_section)
        if sensitivity_md:
            lines += ["## Hiperparametre duyarlılığı", "",
                      "Her tarama için doğrulama F1'ine göre en iyi/en kötü yapılandırma ve test F1 / "
                      "PR-AUC aralığı (aralık genişse hiperparametre etkilidir).", "", sensitivity_md, ""]
        for section in self.sections:
            lines += self._section_md(section)
        path = self.out_dir / "summary.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def _section_md(section: Dict) -> List[str]:
        """Bir rapor bölümünü Markdown satırlarına çevirir."""
        out = [f"## {section['title']}", ""]
        if section.get("description"):
            out += [section["description"], ""]
        if section.get("table"):
            out += [section["table"], ""]
        for fig in section.get("figures", []):
            out += [f"![{fig}](figures/{fig})", ""]
        return out


# =============================================================================
# 4) MLP deneyleri
# =============================================================================

def exp_mlp_init(r: ExperimentRunner) -> None:
    """Ağırlık başlatma (Random / Xavier / He) × aktivasyon (Sigmoid / ReLU)."""
    configs = [(f"{init} + {act}",
                (lambda ds, init=init, act=act: dict(init=init, activation=act, hidden_layers=(32, 32, 32),
                                                     optimizer="gd", learning_rate=GD_LR[ds])))
               for act in ("sigmoid", "relu") for init in ("random", "xavier", "he")]
    r.sweep("mlp_init", "MLP — ağırlık başlatma", "MLP", MLP_DATASETS, configs,
            description=("Başlatmanın etkisi derin ağda belirginleşir; bu yüzden 3 gizli katmanlı "
                         "(32-32-32) ağ ve etkiyi maskelemeyen düz mini-batch GD kullanıldı. "
                         "Random = N(0, 0.01²), Xavier = U(±√(6/(fan_in+fan_out))), He = N(0, 2/fan_in)."),
            param_cols=("init", "activation", "hidden_layers", "optimizer", "learning_rate"))


def exp_mlp_activation(r: ExperimentRunner) -> None:
    """Aktivasyon fonksiyonları — her biri kendine uygun başlatmayla (sigmoid/tanh → Xavier, ReLU → He)."""
    matched = {"sigmoid": "xavier", "tanh": "xavier", "relu": "he", "leaky_relu": "he"}
    configs = [(act, dict(activation=act, init=init)) for act, init in matched.items()]
    r.sweep("mlp_activation", "MLP — aktivasyon fonksiyonu", "MLP", MLP_DATASETS, configs,
            description=("Sigmoid, Tanh, ReLU ve Leaky ReLU (α = 0.01); her aktivasyon kendisi için "
                         "tasarlanmış başlatmayla (sigmoid/tanh → Xavier, ReLU ailesi → He) ve Adam ile eğitildi."),
            param_cols=("activation", "init"))


def exp_mlp_architecture(r: ExperimentRunner) -> None:
    """Gizli katman ve nöron sayıları."""
    archs = [(8,), (32,), (128,), (32, 16), (64, 32, 16)]
    configs = [("-".join(map(str, a)), dict(hidden_layers=a)) for a in archs]
    r.sweep("mlp_architecture", "MLP — gizli katman / nöron sayısı", "MLP", MLP_DATASETS, configs,
            description="Tek katmanlı dar/geniş ağlardan üç katmanlı ağa kadar mimariler (n_params sütunu parametre sayısıdır).",
            param_cols=("hidden_layers",))


def exp_mlp_learning_rate(r: ExperimentRunner) -> None:
    """Öğrenme oranı taraması (düz mini-batch GD)."""
    lrs = (1e-3, 1e-2, 1e-1, 1.0)
    configs = [(f"η={lr:g}", dict(optimizer="gd", learning_rate=lr)) for lr in lrs]
    r.sweep("mlp_learning_rate", "MLP — öğrenme oranı", "MLP", MLP_DATASETS, configs,
            description=("Düz mini-batch GD (batch = 64) ile η ∈ {0.001, 0.01, 0.1, 1}. "
                         "Adam'ın uyarlanır adımları öğrenme oranının etkisini maskeleyeceği için düz GD seçildi."),
            param_cols=("learning_rate", "optimizer"), metric_plot="line", line_param="learning_rate",
            line_label="Öğrenme oranı η (log ölçek)", line_logx=True, conv_color_mode="sequential")


def exp_mlp_l2(r: ExperimentRunner) -> None:
    """L2 regularization katsayısı."""
    lams = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
    configs = [(f"λ={lam:g}", dict(l2=lam)) for lam in lams]
    r.sweep("mlp_l2", "MLP — L2 regularization", "MLP", MLP_DATASETS, configs,
            description=("Amaç fonksiyonuna (λ/2)Σ‖W‖² eklenir; güncelleme W ← (1 − ηλ)W − η∂BCE/∂W olur. "
                         "Not: amaç fonksiyonu λ'ya bağlı olduğundan farklı λ'ların J değerleri doğrudan "
                         "karşılaştırılamaz; yakınsama hızı karşılaştırılabilir."),
            param_cols=("l2",), conv_color_mode="sequential")


def exp_mlp_optimizer(r: ExperimentRunner) -> None:
    """Batch GD, SGD, Mini-Batch GD, Momentum, Adam."""
    configs = [
        ("Batch GD", lambda ds: dict(optimizer="gd", batch_size=None, learning_rate=10 * GD_LR[ds])),
        ("SGD", lambda ds: dict(optimizer="gd", batch_size=1, learning_rate=GD_LR[ds] / 5)),
        ("Mini-Batch GD", lambda ds: dict(optimizer="gd", batch_size=64, learning_rate=GD_LR[ds])),
        ("Momentum", lambda ds: dict(optimizer="momentum", batch_size=64, learning_rate=GD_LR[ds], momentum=0.9)),
        ("Adam", dict(optimizer="adam", batch_size=64, learning_rate=1e-3)),
    ]
    _, histories = r.sweep(
        "mlp_optimizer", "MLP — optimizasyon yöntemi", "MLP", MLP_DATASETS, configs,
        description=("Hepsi aynı epoch sayısıyla (veri üzerinden aynı sayıda geçiş). Her yöntem kendi tipik "
                     "öğrenme oranıyla çalıştırıldı: Batch GD 10η, SGD η/5, Mini-Batch ve Momentum η "
                     "(HTRU2 η=0.05, SMS-TFIDF η=0.2), Adam 0.001. Momentum aynı η ile mini-batch GD'nin "
                     "hızlandırılmış hâlidir. İkinci grafik amaç fonksiyonunu saf eğitim süresine göre gösterir."),
        param_cols=("optimizer", "batch_size", "learning_rate"),
        row_hook=lambda row, p: row.update(batch=("tümü" if p.get("batch_size") is None else p["batch_size"])))
    figures = r.sections[-1]["figures"]
    for ds, by_label in histories.items():
        series = {lab: _xy(h, "time_s", "objective", positive_x=True) for lab, h in by_label.items()}
        figures.append(r.plot_series("mlp_optimizer", f"{ds}_time", series,
                                     title=f"MLP — optimizasyon yöntemi — {ds}: süreye göre",
                                     xlabel="Saf eğitim süresi (s, log ölçek)",
                                     ylabel="J(W) = BCE + (λ/2)·Σ‖W‖²"))


def exp_mlp_class_weight(r: ExperimentRunner) -> None:
    """Sınıf ağırlığı (dengesiz veri: azınlık sınıfın kayba katkısını artırma)."""
    configs = [("ağırlıksız", dict(class_weight=None)), ("balanced", dict(class_weight="balanced"))]
    r.sweep("mlp_class_weight", "MLP — sınıf ağırlığı", "MLP", MLP_DATASETS, configs,
            description=("Ek deney: 'balanced' ağırlıklar w_c = n/(2·n_c) ile pulsar/spam örneklerinin kayba "
                         "katkısı artırılır. Recall genellikle artar, precision düşebilir."),
            param_cols=("class_weight",))


# =============================================================================
# 5) Pegasos deneyleri
# =============================================================================

def exp_peg_lambda(r: ExperimentRunner) -> None:
    """Regularization katsayısı λ (ve buna bağlı η_t = 1/(λt))."""
    lams = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
    configs = [(f"λ={lam:g}", dict(lam=lam)) for lam in lams]
    _, histories = r.sweep(
        "peg_lambda", "Pegasos — λ (regularization)", "Pegasos", PEG_DATASETS, configs,
        description=("λ hem modelin karmaşıklığını hem de adım boyunu (η_t = 1/(λt)) belirler. "
                     "SMS-BoW ve SMS-TFIDF çizgileri aynı grafikte olduğundan gösterim karşılaştırmasını da içerir."),
        param_cols=("lam",), metric_plot="line", line_param="lam", line_label="λ (log ölçek)",
        line_logx=True, conv_color_mode="sequential")
    hist = histories[PEG_DATASETS[0]]
    series = {lab: _xy(h, "iteration", "eta", positive_x=True) for lab, h in hist.items()}
    r.sections[-1]["figures"].append(r.plot_series(
        "peg_lambda", "eta", series, title="Pegasos — öğrenme oranı η_t = 1/(λt)",
        xlabel="İterasyon t (log ölçek)", ylabel="η_t (log ölçek)", color_mode="sequential"))


def exp_peg_batch_size(r: ExperimentRunner) -> None:
    """Mini-batch büyüklüğü k (aynı epoch sayısıyla → T = epochs·n/k)."""
    ks = (1, 4, 16, 64, 256)
    configs = [(f"k={k}", dict(batch_size=k)) for k in ks]
    r.sweep("peg_batch_size", "Pegasos — mini-batch büyüklüğü", "Pegasos", PEG_DATASETS, configs,
            description=("Aynı epoch sayısında k büyüdükçe iterasyon sayısı T = epochs·n/k azalır; alt-gradyan "
                         "daha az gürültülü olur ama η_t daha yavaş küçülür."),
            param_cols=("batch_size",), metric_plot="line", line_param="batch_size",
            line_label="Mini-batch büyüklüğü k (log ölçek)", line_logx=True,
            line_metrics=("f1", "pr_auc", "train_time_s"), conv_color_mode="sequential")


def exp_peg_iterations(r: ExperimentRunner) -> None:
    """İterasyon sayısı T (k = 1), son iterasyon ve iterasyon ortalaması."""
    Ts = (100, 1_000, 10_000) if r.quick else (100, 1_000, 10_000, 100_000, 300_000)
    configs = []
    for T in Ts:
        configs.append((f"T={T:,}".replace(",", "."), dict(max_iter=T, batch_size=1)))
        configs.append((f"T={T:,} ort.".replace(",", "."), dict(max_iter=T, batch_size=1, averaging=True)))

    def hook(row: Dict, params: Dict) -> None:
        """Çizgi grafiği için veri seti + çıktı türü grubunu ekler."""
        row["seri"] = f"{row['dataset']} · {'ortalama' if params.get('averaging') else 'son iterasyon'}"

    r.sweep("peg_iterations", "Pegasos — iterasyon sayısı T", "Pegasos", PEG_DATASETS, configs,
            description=("k = 1 ile T ∈ {10², …, 3·10⁵}. Aynı tohumla kısa koşular uzun koşunun başlangıcı "
                         "olduğundan yakınsama eğrisi yerine son değerler çizildi. 'ort.' = son yarıdaki "
                         "iterasyonların ortalaması (son iterasyonun gürültüsünü azaltır)."),
            param_cols=("max_iter", "averaging"), metric_plot="line", line_param="max_iter",
            line_label="İterasyon sayısı T (log ölçek)", line_logx=True,
            line_metrics=("f1", "final_objective"), line_group="seri", convergence=False,
            scale=False, row_hook=hook)


def exp_peg_epochs(r: ExperimentRunner) -> None:
    """Epoch sayısı (k = 32, her epoch'ta permütasyonla örnekleme)."""
    epochs = (1, 2, 5) if r.quick else (1, 2, 5, 10, 20, 50)
    configs = [(f"{e} epoch", dict(epochs=e, batch_size=32, sampling="permutation")) for e in epochs]
    r.sweep("peg_epochs", "Pegasos — epoch sayısı", "Pegasos", PEG_DATASETS, configs,
            description=("k = 32 ve epoch tabanlı örnekleme (her epoch'ta her örnek tam bir kez görülür). "
                         "İterasyon deneyinden farkı: mini-batch ve tekrarsız örnekleme."),
            param_cols=("epochs", "batch_size", "sampling"), metric_plot="line", line_param="epochs",
            line_label="Epoch sayısı (log ölçek)", line_logx=True,
            line_metrics=("f1", "final_objective"), convergence=False, scale=False)


def exp_peg_lr_schedule(r: ExperimentRunner) -> None:
    """Öğrenme oranı planı: η_t = 1/(λt) ile alternatifler."""
    configs = [
        ("1/(λt) [Pegasos]", dict(lr_schedule="pegasos")),
        ("1/√t", dict(lr_schedule="invsqrt", eta0=1.0)),
        ("sabit 0.1", dict(lr_schedule="constant", eta0=0.1)),
        ("sabit 0.01", dict(lr_schedule="constant", eta0=0.01)),
    ]
    _, histories = r.sweep(
        "peg_lr_schedule", "Pegasos — öğrenme oranı planı", "Pegasos", PEG_DATASETS, configs,
        description=("Pegasos'un η_t = 1/(λt) planı; η₀/√t ve sabit adımlarla karşılaştırıldı (λ = 1e-4, "
                     "projeksiyon açık). 1/(λt) başta çok büyük adım atar (t = 1'de 10⁴), hızla küçülür; "
                     "güçlü konvekslikten gelen bu seçim O(1/(λT)) hızını garanti eder."),
        param_cols=("lr_schedule", "eta0"))
    hist = histories[PEG_DATASETS[0]]
    series = {lab: _xy(h, "iteration", "eta", positive_x=True) for lab, h in hist.items()}
    r.sections[-1]["figures"].append(r.plot_series(
        "peg_lr_schedule", "eta", series, title="Pegasos — öğrenme oranı planları: η_t",
        xlabel="İterasyon t (log ölçek)", ylabel="η_t (log ölçek)"))


def exp_peg_projection(r: ExperimentRunner) -> None:
    """Projeksiyon adımının (‖w‖ ≤ 1/√λ) ağırlık vektörüne ve modele etkisi."""
    lams = (1e-5, 1e-3, 1e-1)
    configs = []
    for lam in lams:
        for proj in (True, False):
            configs.append((f"λ={lam:g} · {'açık' if proj else 'kapalı'}", dict(lam=lam, projection=proj)))
    _, histories = r.sweep(
        "peg_projection", "Pegasos — projeksiyon adımı", "Pegasos", PEG_DATASETS, configs,
        description=("Her λ için projeksiyon açık/kapalı. ‖w‖ grafiğinde noktalı çizgiler 1/√λ yarıçapıdır. "
                     "Küçük λ'da η_t başlangıçta çok büyük olduğundan projeksiyonsuz ‖w‖ yarıçapın çok üstüne "
                     "çıkar; projeksiyon bu aşımı keser. w_norm = son ‖w‖, n_projections = projeksiyonun "
                     "devreye girdiği adım sayısı."),
        param_cols=("lam", "projection"))
    figures = r.sections[-1]["figures"]
    for ds, by_label in histories.items():
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        for i, lam in enumerate(lams):
            color = CATEGORICAL_COLORS[i]
            for proj, style in ((True, "-"), (False, "--")):
                label = f"λ={lam:g} · {'açık' if proj else 'kapalı'}"
                x, y = _xy(by_label[label], "iteration", "w_norm", positive_x=True)
                keep = y > 0
                ax.plot(x[keep], y[keep], color=color, linestyle=style, linewidth=2, label=label)
            radius = 1.0 / math.sqrt(lam)
            ax.axhline(radius, color="#9c9c9c", linestyle=":", linewidth=1)
            ax.annotate(f"1/√λ = {radius:.3g}", xy=(1.0, radius), xycoords=("axes fraction", "data"),
                        xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=8, color="#666666")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("İterasyon t (log ölçek)")
        ax.set_ylabel("‖w‖ (log ölçek)")
        ax.set_title(f"Pegasos — projeksiyonun ‖w‖'ye etkisi — {ds}", fontsize=11)
        style_axes(ax, grid_axis="y")
        add_legend(ax)
        path = r._fig_path("peg_projection", ds, "wnorm")
        save_figure(fig, path)
        figures.append(path.name)


def exp_peg_class_weight(r: ExperimentRunner) -> None:
    """Sınıf ağırlıklı hinge kaybı."""
    configs = [("ağırlıksız", dict(class_weight=None)), ("balanced", dict(class_weight="balanced"))]
    r.sweep("peg_class_weight", "Pegasos — sınıf ağırlığı", "Pegasos", PEG_DATASETS, configs,
            description=("Ek deney: hinge kaybı c_i = n/(2·n_c) ile ağırlıklandırıldı (projeksiyon yarıçapı "
                         "√(mean(c)/λ) olarak güncellenir)."),
            param_cols=("class_weight",))


# =============================================================================
# 6) Karşılaştırmalı deneyler
# =============================================================================

def exp_sms_representation(r: ExperimentRunner) -> None:
    """SMS: BoW vs TF-IDF, iki model de temel ayarlarıyla."""
    rows, histories = [], {"MLP": {}, "Pegasos": {}}
    for model in ("MLP", "Pegasos"):
        for ds in ("SMS-BoW", "SMS-TFIDF"):
            params = r.params_for(model, ds, {})
            res = r.train_eval(model, ds, params, r.seed)
            row = r._row("sms_representation", model, ds, f"{model} · {ds.split('-')[1]}", res, ())
            rows.append(row)
            histories[model][ds] = res["history"]
    df = pd.DataFrame(rows)
    r.sweep_tables["sms_representation"] = df
    md = r.save_tables("sms_representation", df)
    r.save_histories("sms_representation", histories)
    path = r._fig_path("sms_representation", "metrics")
    plot_metric_bars(df.rename(columns={"config": "Model · Gösterim"}), "Model · Gösterim",
                     metrics=("precision", "recall", "f1", "pr_auc"),
                     title="SMS — BoW ve TF-IDF karşılaştırması (test)", save_path=path)
    bow, tfidf = r.datasets["SMS-BoW"], r.datasets["SMS-TFIDF"]
    desc = (f"Aynı bölme ve aynı sözlük ({bow.n_features} terim, seyreklik "
            f"%{100 * float(np.mean(bow.X_train == 0)):.2f}). BoW ham terim sayımları, TF-IDF ise "
            "idf ağırlıklı ve L2 normalize vektörlerdir. Pegasos'un λ taramasında da iki gösterim ayrı çizgilerdir.")
    r.sections.append(dict(name="sms_representation", title="SMS — BoW vs TF-IDF", description=desc,
                           table=md, figures=[path.name]))


def exp_final(r: ExperimentRunner) -> None:
    """
    Final: her (model, veri seti) için doğrulama F1'ine göre seçilen yapılandırma,
    birden fazla tohumla yeniden eğitilir; test metrikleri ortalama ± std raporlanır.
    """
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_time_s", "predict_time_s"]
    rows, first_runs = [], {}
    for ds in ALL_DATASETS:
        for model in ("MLP", "Pegasos"):
            choice = r.best_candidate(model, ds)
            runs = [r.train_eval(model, ds, choice["params"], seed) for seed in r.final_seeds]
            first_runs[(model, ds)] = runs[0]
            row = {"dataset": ds, "model": model,
                   "seçilen yapılandırma": f"{choice['experiment']}: {choice['config']}"}
            for key in metric_keys:
                values = np.array([run["test"][key] for run in runs], dtype=float)
                row[key] = float(np.nanmean(values))
                row[f"{key}_std"] = float(np.nanstd(values))
            row["cm (ilk tohum)"] = _cm_text(runs[0]["test"])
            rows.append(row)
            print(f"   {ds:<9} {model:<8} ← {row['seçilen yapılandırma']:<40} "
                  f"F1={row['f1']:.3f}±{row['f1_std']:.3f}  recall={row['recall']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(r.tab_dir / "final_comparison.csv", index=False, encoding="utf-8")

    def pm(key: str, fmt: str) -> pd.Series:
        """``ortalama ± std`` metin sütunu."""
        return df.apply(lambda x: f"{x[key]:{fmt}} ± {x[key + '_std']:{fmt}}", axis=1)

    md_df = pd.DataFrame({
        "dataset": df["dataset"], "model": df["model"], "seçilen yapılandırma": df["seçilen yapılandırma"],
        **{k: pm(k, ".4f") for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")},
        "train_time_s": pm("train_time_s", ".3g"), "predict_time_s": pm("predict_time_s", ".3g"),
        "CM (TN/FP/FN/TP)": df["cm (ilk tohum)"],
    })
    md = dataframe_to_markdown(md_df)
    (r.tab_dir / "final_comparison.md").write_text(md + "\n", encoding="utf-8")

    figures: List[str] = []
    for ds in ALL_DATASETS:
        data = r.datasets[ds]
        cms = {f"{m} — {ds}": confusion_matrix_2x2(data.y_test, first_runs[(m, ds)]["y_pred"])
               for m in ("MLP", "Pegasos")}
        path = r._fig_path("final", ds, "confusion")
        plot_confusion_matrices(cms, data.class_names, suptitle=f"Karışıklık matrisleri — {ds} (test)",
                                ncols=2, save_path=path)
        figures.append(path.name)
        curves = {m: (data.y_test, first_runs[(m, ds)]["y_score"]) for m in ("MLP", "Pegasos")}
        for kind, func in (("roc", plot_roc_curves), ("pr", plot_pr_curves)):
            path = r._fig_path("final", ds, kind)
            func(curves, title=f"{'ROC' if kind == 'roc' else 'Precision-Recall'} — {ds} (test)",
                 colors=MODEL_COLORS, save_path=path)
            figures.append(path.name)

    for model in ("MLP", "Pegasos"):
        info = MODEL_PLOT_INFO[model]
        series, xs = {}, {}
        for ds in ALL_DATASETS:
            xs[ds], series[ds] = _xy(first_runs[(model, ds)]["history"], info["xkey"], info["ykey"],
                                     positive_x=info["logx"])
        path = r._fig_path("final", model, "convergence")
        plot_convergence(series, title=f"{model} — seçilen yapılandırmaların yakınsaması",
                         xlabel=info["xlabel"], ylabel=info["ylabel"], logy=True, logx=info["logx"],
                         x_values=xs, save_path=path)
        figures.append(path.name)

    bars = df.assign(**{"Model · Veri": df["model"] + " · " + df["dataset"]})
    path = r._fig_path("final", "metrics")
    plot_metric_bars(bars, "Model · Veri", metrics=("precision", "recall", "f1", "pr_auc"),
                     title="Final karşılaştırma (test, tohum ortalaması)", save_path=path)
    figures.append(path.name)
    path = r._fig_path("final", "times")
    plot_time_comparison(bars, "Model · Veri", title="Eğitim ve tahmin süreleri (tohum ortalaması)",
                         save_path=path)
    figures.append(path.name)

    r.final_section = dict(
        name="final", title="Final karşılaştırma — MLP vs Pegasos",
        description=(f"Her model ve veri seti için taramalardaki en yüksek doğrulama F1'li yapılandırma "
                     f"seçildi ve {len(r.final_seeds)} tohumla yeniden eğitildi. Tablo test metriklerinin "
                     "ortalama ± standart sapmasıdır; karışıklık matrisi ilk tohuma aittir."),
        table=md, figures=figures)


# =============================================================================
# 7) Deney kaydı ve komut satırı
# =============================================================================

#: Deney adı → (fonksiyon, kısa açıklama). Sıra = çalıştırma sırası (final en sonda olmalı).
EXPERIMENTS: Dict[str, Tuple[Callable[[ExperimentRunner], None], str]] = {
    "mlp_init": (exp_mlp_init, "MLP: Random / Xavier / He başlatma × Sigmoid / ReLU"),
    "mlp_activation": (exp_mlp_activation, "MLP: Sigmoid, Tanh, ReLU, Leaky ReLU"),
    "mlp_architecture": (exp_mlp_architecture, "MLP: gizli katman ve nöron sayıları"),
    "mlp_learning_rate": (exp_mlp_learning_rate, "MLP: öğrenme oranı (mini-batch GD)"),
    "mlp_l2": (exp_mlp_l2, "MLP: L2 regularization"),
    "mlp_optimizer": (exp_mlp_optimizer, "MLP: Batch GD, SGD, Mini-Batch GD, Momentum, Adam"),
    "mlp_class_weight": (exp_mlp_class_weight, "MLP: sınıf ağırlığı (ek)"),
    "peg_lambda": (exp_peg_lambda, "Pegasos: λ ve η_t = 1/(λt)"),
    "peg_batch_size": (exp_peg_batch_size, "Pegasos: mini-batch büyüklüğü"),
    "peg_iterations": (exp_peg_iterations, "Pegasos: iterasyon sayısı (+ iterasyon ortalaması)"),
    "peg_epochs": (exp_peg_epochs, "Pegasos: epoch sayısı"),
    "peg_lr_schedule": (exp_peg_lr_schedule, "Pegasos: öğrenme oranı planı"),
    "peg_projection": (exp_peg_projection, "Pegasos: projeksiyon adımı"),
    "peg_class_weight": (exp_peg_class_weight, "Pegasos: sınıf ağırlığı (ek)"),
    "sms_representation": (exp_sms_representation, "SMS: BoW vs TF-IDF (iki model)"),
    "final": (exp_final, "Final: MLP vs Pegasos (doğrulamaya göre seçim, çoklu tohum)"),
}


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Komut satırı giriş noktası (bkz. modül açıklaması)."""
    parser = argparse.ArgumentParser(description="MLP ve Pegasos SVM deneylerini çalıştırır.")
    parser.add_argument("--quick", action="store_true",
                        help="Hızlı duman testi: epoch/iterasyonları küçültür, çıktıyı results_quick/ altına yazar.")
    parser.add_argument("--only", nargs="+", metavar="DENEY", help="Yalnızca bu deneyleri çalıştır.")
    parser.add_argument("--list", action="store_true", help="Deney adlarını listele ve çık.")
    parser.add_argument("--data-dir", default=None, help="Veri klasörü (varsayılan: data/raw).")
    parser.add_argument("--out", default=None, help="Çıktı klasörü (varsayılan: results/ veya results_quick/).")
    parser.add_argument("--seed", type=int, default=42, help="Tarama tohumu (varsayılan 42).")
    parser.add_argument("--resume", action="store_true",
                        help="Aynı çıktı klasöründeki önceki koşunun üstüne devam et (deneyleri parça parça çalıştırmak için).")
    args = parser.parse_args(argv)

    if args.list:
        for name, (_, desc) in EXPERIMENTS.items():
            print(f"{name:<20} {desc}")
        return

    selected = args.only or list(EXPERIMENTS)
    unknown = [n for n in selected if n not in EXPERIMENTS]
    if unknown:
        parser.error(f"Bilinmeyen deney(ler): {unknown}. Geçerli adlar için --list kullanın.")
    selected = [n for n in EXPERIMENTS if n in selected]  # kayıt sırasına göre (final en sonda)

    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "results_quick" if args.quick else RESULTS_DIR)
    print(f"Veri yükleniyor… (çıktı: {out_dir})", flush=True)
    datasets = load_all_datasets(args.data_dir, random_state=args.seed)
    runner = ExperimentRunner(datasets, out_dir, seed=args.seed, quick=args.quick)
    if args.resume and runner.load_state():
        done = sorted({c["experiment"] for c in runner.candidates} | {s["name"] for s in runner.sections})
        print(f"Önceki durum yüklendi; tamamlanmış deneyler: {', '.join(done) or '-'}", flush=True)
    runner.write_dataset_overview()

    for name in selected:
        func, desc = EXPERIMENTS[name]
        print(f"\n▶ {name} — {desc}", flush=True)
        t0 = time.perf_counter()
        runner.reset_experiment(name)
        func(runner)
        runner.save_state()
        print(f"  ✓ {name} tamamlandı ({time.perf_counter() - t0:.1f} s)", flush=True)

    sensitivity = runner.write_sensitivity()
    summary = runner.write_summary(sensitivity)
    runner.save_state()
    total = time.perf_counter() - runner.started
    print(f"\nBitti ({total / 60:.1f} dk). Özet rapor: {summary}")


if __name__ == "__main__":
    main()
