"""
mlp_svm_from_scratch
====================

NumPy ile sıfırdan yazılmış Multi-Layer Perceptron (MLP) ve Pegasos tabanlı
SVM sınıflandırıcıları ile bunların HTRU2 ve SMS Spam veri setleri üzerindeki
deneysel karşılaştırması.

Modüller
--------
data_utils   : Veri indirme/yükleme, bölme, ölçekleme, saf NumPy BoW ve TF-IDF.
metrics      : Değerlendirme metrikleri, zamanlama, sonuç tabloları ve grafikler.
mlp          : NumPy MLP — forward/backward propagation, başlatma, GD/Momentum/Adam.
pegasos_svm  : Pegasos alt-gradyan SVM çözücüsü (projeksiyon, lr planları).
experiments  : Tüm deneyleri koşturan, tablo/grafik/özet rapor üreten betik.
"""
