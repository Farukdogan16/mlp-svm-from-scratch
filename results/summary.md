# Deney Sonuçları — NumPy MLP vs Pegasos SVM

- Tarih: 2026-12-09 22:58
- Mod: tam
- Tarama tohumu: 42 · final tohumları: 42, 43, 44
- Toplam süre: 3.7 dk
- Ortam: Python 3.10.12, NumPy 2.2.6, Linux x86_64, 4 çekirdek
- İşlemci: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz

## Yöntem notları

- Bölme: katmanlı %70 eğitim / %10 doğrulama / %20 test. Ölçekleyici ve vektörleştirici yalnızca eğitim bölümüne fit edildi.
- Taramalarda yalnızca incelenen hiperparametre değişir; diğerleri temel ayardadır.
- Tablolardaki metrikler TEST bölümüne aittir; `val_f1` yalnızca seçim içindir.
- Final karşılaştırmada yapılandırma doğrulama F1'ine göre seçildi ve 3 tohumla yeniden eğitildi (ortalama ± std).
- PR-AUC = Average Precision. CM sütunu = TN/FP/FN/TP.
- Eğitim süresi saf optimizasyon süresidir (yakınsama ölçümleri hariç).
- Amaç fonksiyonları: MLP `J(W) = BCE + (λ/2)Σ‖W‖²`, Pegasos `f(w) = (λ/2)‖w‖² + hinge`.

## Veri setleri

| dataset | split | n_samples | n_positive | positive_ratio | n_features | sparsity |
| --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | train | 12528 | 1147 | 0.0916 | 8 | 0.0000 |
| HTRU2 | val | 1790 | 164 | 0.0916 | 8 | 0.0000 |
| HTRU2 | test | 3580 | 328 | 0.0916 | 8 | 0.0000 |
| SMS-BoW | train | 3901 | 523 | 0.1341 | 2991 | 0.9959 |
| SMS-BoW | val | 558 | 75 | 0.1344 | 2991 | 0.9960 |
| SMS-BoW | test | 1115 | 149 | 0.1336 | 2991 | 0.9959 |
| SMS-TFIDF | train | 3901 | 523 | 0.1341 | 2991 | 0.9959 |
| SMS-TFIDF | val | 558 | 75 | 0.1344 | 2991 | 0.9960 |
| SMS-TFIDF | test | 1115 | 149 | 0.1336 | 2991 | 0.9959 |

## Final karşılaştırma — MLP vs Pegasos

Her model ve veri seti için taramalardaki en yüksek doğrulama F1'li yapılandırma seçildi ve 3 tohumla yeniden eğitildi. Tablo test metriklerinin ortalama ± standart sapmasıdır; karışıklık matrisi ilk tohuma aittir.

| dataset | model | seçilen yapılandırma | accuracy | precision | recall | f1 | roc_auc | pr_auc | train_time_s | predict_time_s | CM (TN/FP/FN/TP) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | MLP | mlp_init: he + relu | 0.9807 ± 0.0002 | 0.9250 ± 0.0142 | 0.8598 ± 0.0151 | 0.8910 ± 0.0021 | 0.9762 ± 0.0010 | 0.9322 ± 0.0005 | 0.842 ± 0.0311 | 0.00106 ± 0.000173 | 3226/26/42/286 |
| HTRU2 | Pegasos | peg_epochs: 2 epoch | 0.9496 ± 0.0318 | 0.7330 ± 0.1903 | 0.8730 ± 0.0440 | 0.7786 ± 0.1035 | 0.9538 ± 0.0103 | 0.9028 ± 0.0222 | 0.00905 ± 0.000383 | 5.04e-05 ± 2.79e-06 | 3240/12/62/266 |
| SMS-BoW | MLP | sms_representation: MLP · BoW | 0.9892 ± 0.0000 | 0.9858 ± 0.0000 | 0.9329 ± 0.0000 | 0.9586 ± 0.0000 | 0.9847 ± 0.0009 | 0.9727 ± 0.0009 | 1.01 ± 0.0213 | 0.00373 ± 0.000645 | 964/2/10/139 |
| SMS-BoW | Pegasos | peg_epochs: 50 epoch | 0.9889 ± 0.0008 | 0.9790 ± 0.0001 | 0.9374 ± 0.0063 | 0.9577 ± 0.0034 | 0.9878 ± 0.0003 | 0.9768 ± 0.0005 | 0.364 ± 0.0131 | 0.000782 ± 1.81e-05 | 963/3/8/141 |
| SMS-TFIDF | MLP | mlp_class_weight: balanced | 0.9907 ± 0.0004 | 0.9727 ± 0.0001 | 0.9575 ± 0.0032 | 0.9650 ± 0.0017 | 0.9938 ± 0.0001 | 0.9820 ± 0.0001 | 0.984 ± 0.0502 | 0.00295 ± 7.08e-05 | 962/4/7/142 |
| SMS-TFIDF | Pegasos | peg_lambda: λ=1e-06 | 0.9913 ± 0.0011 | 0.9752 ± 0.0126 | 0.9597 ± 0.0055 | 0.9673 ± 0.0040 | 0.9923 ± 0.0006 | 0.9833 ± 0.0008 | 0.793 ± 0.0367 | 0.000838 ± 1.57e-05 | 961/5/6/143 |

![final_htru2_confusion.png](figures/final_htru2_confusion.png)

![final_htru2_roc.png](figures/final_htru2_roc.png)

![final_htru2_pr.png](figures/final_htru2_pr.png)

![final_sms_bow_confusion.png](figures/final_sms_bow_confusion.png)

![final_sms_bow_roc.png](figures/final_sms_bow_roc.png)

![final_sms_bow_pr.png](figures/final_sms_bow_pr.png)

![final_sms_tfidf_confusion.png](figures/final_sms_tfidf_confusion.png)

![final_sms_tfidf_roc.png](figures/final_sms_tfidf_roc.png)

![final_sms_tfidf_pr.png](figures/final_sms_tfidf_pr.png)

![final_mlp_convergence.png](figures/final_mlp_convergence.png)

![final_pegasos_convergence.png](figures/final_pegasos_convergence.png)

![final_metrics.png](figures/final_metrics.png)

![final_times.png](figures/final_times.png)

## Hiperparametre duyarlılığı

Her tarama için doğrulama F1'ine göre en iyi/en kötü yapılandırma ve test F1 / PR-AUC aralığı (aralık genişse hiperparametre etkilidir).

| experiment | model | dataset | n_configs | best_config (val F1) | worst_config (val F1) | f1_test_best | f1_test_range | pr_auc_test_range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mlp_l2 | MLP | SMS-TFIDF | 6 | λ=1e-05 | λ=0.1 | 0.975945 | 0.975945 | 0.0751081 |
| mlp_optimizer | MLP | SMS-TFIDF | 5 | Adam | Batch GD | 0.975945 | 0.975945 | 0.0612472 |
| peg_lambda | Pegasos | SMS-TFIDF | 6 | λ=1e-06 | λ=0.1 | 0.962963 | 0.972414 | 0.0376694 |
| peg_projection | Pegasos | SMS-TFIDF | 6 | λ=1e-05 · açık | λ=0.1 · açık | 0.972414 | 0.972414 | 0.0370339 |
| mlp_init | MLP | SMS-TFIDF | 6 | he + relu | random + sigmoid | 0.969697 | 0.969697 | 0.880253 |
| peg_iterations | Pegasos | SMS-TFIDF | 10 | T=100.000 | T=100 | 0.965753 | 0.969072 | 0.128894 |
| mlp_learning_rate | MLP | SMS-TFIDF | 4 | η=1 | η=0.001 | 0.965517 | 0.965517 | 0.829925 |
| mlp_init | MLP | HTRU2 | 6 | he + relu | random + sigmoid | 0.89375 | 0.89375 | 0.142307 |
| peg_iterations | Pegasos | SMS-BoW | 10 | T=100.000 | T=100 ort. | 0.954386 | 0.545004 | 0.407147 |
| peg_iterations | Pegasos | HTRU2 | 10 | T=10.000 ort. | T=100 | 0.881967 | 0.507736 | 0.0418458 |
| peg_class_weight | Pegasos | HTRU2 | 2 | ağırlıksız | balanced | 0.862355 | 0.212837 | 0.0178115 |
| mlp_l2 | MLP | HTRU2 | 6 | λ=0.0001 | λ=0.1 | 0.887122 | 0.200496 | 0.0264827 |
| peg_epochs | Pegasos | HTRU2 | 6 | 2 epoch | 20 epoch | 0.877888 | 0.115724 | 0.0777443 |
| peg_lambda | Pegasos | SMS-BoW | 6 | λ=0.0001 | λ=0.1 | 0.958621 | 0.0889559 | 0.0263326 |
| peg_projection | Pegasos | SMS-BoW | 6 | λ=0.001 · açık | λ=0.1 · açık | 0.954704 | 0.0889559 | 0.0263326 |
| mlp_activation | MLP | SMS-TFIDF | 4 | tanh | sigmoid | 0.975945 | 0.0878853 | 0.0030301 |
| peg_projection | Pegasos | HTRU2 | 6 | λ=1e-05 · kapalı | λ=0.1 · açık | 0.874194 | 0.0798133 | 0.0294693 |
| peg_lambda | Pegasos | HTRU2 | 6 | λ=0.0001 | λ=0.1 | 0.862355 | 0.0798133 | 0.0540635 |
| peg_epochs | Pegasos | SMS-TFIDF | 6 | 20 epoch | 2 epoch | 0.972414 | 0.0795567 | 0.0144283 |
| peg_epochs | Pegasos | SMS-BoW | 6 | 50 epoch | 2 epoch | 0.962457 | 0.0685505 | 0.024901 |
| mlp_learning_rate | MLP | HTRU2 | 4 | η=1 | η=0.001 | 0.872611 | 0.0639876 | 0.0179379 |
| mlp_class_weight | MLP | HTRU2 | 2 | ağırlıksız | balanced | 0.887122 | 0.0590619 | 0.000509011 |
| peg_lr_schedule | Pegasos | SMS-TFIDF | 4 | 1/(λt) [Pegasos] | 1/√t | 0.962199 | 0.0326218 | 0.00628024 |
| peg_batch_size | Pegasos | HTRU2 | 5 | k=4 | k=1 | 0.871711 | 0.0236804 | 0.0308963 |
| peg_lr_schedule | Pegasos | HTRU2 | 4 | sabit 0.01 | sabit 0.1 | 0.876033 | 0.0214422 | 0.0134956 |
| peg_class_weight | Pegasos | SMS-BoW | 2 | ağırlıksız | balanced | 0.958621 | 0.0194315 | 0.00517305 |
| peg_batch_size | Pegasos | SMS-TFIDF | 5 | k=4 | k=256 | 0.962712 | 0.0183679 | 0.00237376 |
| mlp_optimizer | MLP | HTRU2 | 5 | SGD | Batch GD | 0.872786 | 0.0143366 | 0.011015 |
| mlp_class_weight | MLP | SMS-TFIDF | 2 | balanced | ağırlıksız | 0.962712 | 0.0132332 | 0.000292352 |
| peg_lr_schedule | Pegasos | SMS-BoW | 4 | 1/√t | sabit 0.1 | 0.955326 | 0.010427 | 0.00719408 |
| peg_batch_size | Pegasos | SMS-BoW | 5 | k=64 | k=256 | 0.955326 | 0.0100764 | 0.00872965 |
| mlp_architecture | MLP | HTRU2 | 5 | 32-16 | 32 | 0.886435 | 0.00915119 | 0.0017103 |
| peg_class_weight | Pegasos | SMS-TFIDF | 2 | ağırlıksız | balanced | 0.962199 | 0.00886598 | 1.69572e-05 |
| mlp_architecture | MLP | SMS-TFIDF | 5 | 8 | 128 | 0.972414 | 0.00353122 | 0.0056215 |
| mlp_activation | MLP | HTRU2 | 4 | relu | sigmoid | 0.887122 | 0.0028118 | 0.0035312 |

## MLP — ağırlık başlatma

Başlatmanın etkisi derin ağda belirginleşir; bu yüzden 3 gizli katmanlı (32-32-32) ağ ve etkiyi maskelemeyen düz mini-batch GD kullanıldı. Random = N(0, 0.01²), Xavier = U(±√(6/(fan_in+fan_out))), He = N(0, 2/fan_in).

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | random + sigmoid | 0.9084 | 0.0000 | 0.0000 | 0.0000 | 0.9358 | 0.7905 | 3252/0/328/0 | 1.741 | 0.009005 | 0 | 0.306197 | 2433 | False |
| HTRU2 | xavier + sigmoid | 0.9796 | 0.9412 | 0.8293 | 0.8817 | 0.9689 | 0.9233 | 3235/17/56/272 | 1.707 | 0.007896 | 0.861842 | 0.0876648 | 2433 | False |
| HTRU2 | he + sigmoid | 0.9796 | 0.9412 | 0.8293 | 0.8817 | 0.9710 | 0.9250 | 3235/17/56/272 | 1.768 | 0.006805 | 0.865574 | 0.0897958 | 2433 | False |
| HTRU2 | random + relu | 0.9084 | 0.0000 | 0.0000 | 0.0000 | 0.9596 | 0.8829 | 3252/0/328/0 | 0.8135 | 0.0008175 | 0 | 0.306062 | 2433 | False |
| HTRU2 | xavier + relu | 0.9799 | 0.9103 | 0.8659 | 0.8875 | 0.9759 | 0.9320 | 3224/28/44/284 | 0.8119 | 0.001122 | 0.896552 | 0.0683931 | 2433 | False |
| HTRU2 | he + relu | 0.9810 | 0.9167 | 0.8720 | 0.8938 | 0.9769 | 0.9328 | 3226/26/42/286 | 0.7881 | 0.0008406 | 0.899371 | 0.0721465 | 2433 | False |
| SMS-TFIDF | random + sigmoid | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.3661 | 0.1044 | 966/0/149/0 | 0.8305 | 0.004785 | 0 | 0.394937 | 97889 | False |
| SMS-TFIDF | xavier + sigmoid | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9443 | 0.8011 | 966/0/149/0 | 0.8043 | 0.004775 | 0 | 0.399991 | 97889 | False |
| SMS-TFIDF | he + sigmoid | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9662 | 0.8910 | 966/0/149/0 | 0.7935 | 0.00467 | 0 | 0.403081 | 97889 | False |
| SMS-TFIDF | random + relu | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.7712 | 0.4445 | 966/0/149/0 | 0.7408 | 0.002988 | 0 | 0.394519 | 97889 | False |
| SMS-TFIDF | xavier + relu | 0.9901 | 0.9929 | 0.9329 | 0.9619 | 0.9929 | 0.9840 | 965/1/10/139 | 0.6813 | 0.003051 | 0.931507 | 0.0142505 | 97889 | False |
| SMS-TFIDF | he + relu | 0.9919 | 0.9730 | 0.9664 | 0.9697 | 0.9934 | 0.9847 | 962/4/5/144 | 0.6773 | 0.003576 | 0.940397 | 0.0149975 | 97889 | False |

![mlp_init_htru2_convergence.png](figures/mlp_init_htru2_convergence.png)

![mlp_init_sms_tfidf_convergence.png](figures/mlp_init_sms_tfidf_convergence.png)

![mlp_init_htru2_metrics.png](figures/mlp_init_htru2_metrics.png)

![mlp_init_sms_tfidf_metrics.png](figures/mlp_init_sms_tfidf_metrics.png)

## MLP — aktivasyon fonksiyonu

Sigmoid, Tanh, ReLU ve Leaky ReLU (α = 0.01); her aktivasyon kendisi için tasarlanmış başlatmayla (sigmoid/tanh → Xavier, ReLU ailesi → He) ve Adam ile eğitildi.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | sigmoid | 0.9802 | 0.9298 | 0.8476 | 0.8868 | 0.9707 | 0.9306 | 3231/21/50/278 | 0.9611 | 0.00185 | 0.876623 | 0.0746742 | 289 | False |
| HTRU2 | tanh | 0.9802 | 0.9269 | 0.8506 | 0.8871 | 0.9788 | 0.9341 | 3230/22/49/279 | 0.706 | 0.0004518 | 0.878205 | 0.0676805 | 289 | False |
| HTRU2 | relu | 0.9802 | 0.9269 | 0.8506 | 0.8871 | 0.9766 | 0.9311 | 3230/22/49/279 | 0.7359 | 0.0002801 | 0.88535 | 0.0666261 | 289 | False |
| HTRU2 | leaky_relu | 0.9796 | 0.9208 | 0.8506 | 0.8843 | 0.9765 | 0.9312 | 3228/24/49/279 | 0.8877 | 0.0004372 | 0.881789 | 0.0665955 | 289 | False |
| SMS-TFIDF | sigmoid | 0.9731 | 1.0000 | 0.7987 | 0.8881 | 0.9922 | 0.9798 | 966/0/30/119 | 0.9093 | 0.003733 | 0.880597 | 0.15066 | 95777 | False |
| SMS-TFIDF | tanh | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9942 | 0.9828 | 966/0/7/142 | 0.9599 | 0.003441 | 0.945946 | 0.0247527 | 95777 | False |
| SMS-TFIDF | relu | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9818 | 966/0/7/142 | 0.9498 | 0.003299 | 0.945946 | 0.0242225 | 95777 | False |
| SMS-TFIDF | leaky_relu | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9817 | 966/0/7/142 | 0.8849 | 0.003029 | 0.945946 | 0.0242489 | 95777 | False |

![mlp_activation_htru2_convergence.png](figures/mlp_activation_htru2_convergence.png)

![mlp_activation_sms_tfidf_convergence.png](figures/mlp_activation_sms_tfidf_convergence.png)

![mlp_activation_htru2_metrics.png](figures/mlp_activation_htru2_metrics.png)

![mlp_activation_sms_tfidf_metrics.png](figures/mlp_activation_sms_tfidf_metrics.png)

## MLP — gizli katman / nöron sayısı

Tek katmanlı dar/geniş ağlardan üç katmanlı ağa kadar mimariler (n_params sütunu parametre sayısıdır).

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | 8 | 0.9802 | 0.9386 | 0.8384 | 0.8857 | 0.9755 | 0.9326 | 3234/18/53/275 | 0.5328 | 0.0001448 | 0.872964 | 0.069104 | 81 | False |
| HTRU2 | 32 | 0.9804 | 0.9418 | 0.8384 | 0.8871 | 0.9749 | 0.9309 | 3235/17/53/275 | 0.5895 | 0.0003635 | 0.872131 | 0.0692441 | 321 | False |
| HTRU2 | 128 | 0.9813 | 0.9223 | 0.8689 | 0.8948 | 0.9756 | 0.9312 | 3228/24/43/285 | 0.7826 | 0.001441 | 0.88254 | 0.0695918 | 1281 | False |
| HTRU2 | 32-16 | 0.9799 | 0.9183 | 0.8567 | 0.8864 | 0.9768 | 0.9321 | 3227/25/47/281 | 0.8134 | 0.0004713 | 0.886076 | 0.066715 | 833 | False |
| HTRU2 | 64-32-16 | 0.9810 | 0.9221 | 0.8659 | 0.8931 | 0.9764 | 0.9318 | 3228/24/44/284 | 1.305 | 0.001184 | 0.883281 | 0.0657678 | 3201 | False |
| SMS-TFIDF | 8 | 0.9928 | 1.0000 | 0.9463 | 0.9724 | 0.9908 | 0.9784 | 966/0/8/141 | 0.514 | 0.001572 | 0.945946 | 0.0372189 | 23945 | False |
| SMS-TFIDF | 32 | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9818 | 966/0/7/142 | 0.9159 | 0.003903 | 0.945946 | 0.0242225 | 95777 | False |
| SMS-TFIDF | 128 | 0.9928 | 1.0000 | 0.9463 | 0.9724 | 0.9931 | 0.9840 | 966/0/8/141 | 4.948 | 0.009159 | 0.938776 | 0.0172356 | 383105 | False |
| SMS-TFIDF | 32-16 | 0.9928 | 0.9930 | 0.9530 | 0.9726 | 0.9933 | 0.9834 | 965/1/7/142 | 1.097 | 0.003085 | 0.945946 | 0.00903072 | 96289 | False |
| SMS-TFIDF | 64-32-16 | 0.9928 | 1.0000 | 0.9463 | 0.9724 | 0.9918 | 0.9824 | 966/0/8/141 | 1.983 | 0.004757 | 0.945205 | 0.0063907 | 194113 | False |

![mlp_architecture_htru2_convergence.png](figures/mlp_architecture_htru2_convergence.png)

![mlp_architecture_sms_tfidf_convergence.png](figures/mlp_architecture_sms_tfidf_convergence.png)

![mlp_architecture_htru2_metrics.png](figures/mlp_architecture_htru2_metrics.png)

![mlp_architecture_sms_tfidf_metrics.png](figures/mlp_architecture_sms_tfidf_metrics.png)

## MLP — öğrenme oranı

Düz mini-batch GD (batch = 64) ile η ∈ {0.001, 0.01, 0.1, 1}. Adam'ın uyarlanır adımları öğrenme oranının etkisini maskeleyeceği için düz GD seçildi.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | η=0.001 | 0.9726 | 0.9915 | 0.7073 | 0.8256 | 0.9614 | 0.9162 | 3250/2/96/232 | 0.4843 | 0.0002865 | 0.82807 | 0.102146 | 289 | False |
| HTRU2 | η=0.01 | 0.9810 | 0.9514 | 0.8354 | 0.8896 | 0.9701 | 0.9296 | 3238/14/54/274 | 0.4633 | 0.0002668 | 0.869281 | 0.0736007 | 289 | False |
| HTRU2 | η=0.1 | 0.9796 | 0.9293 | 0.8415 | 0.8832 | 0.9778 | 0.9310 | 3231/21/52/276 | 0.4379 | 0.0006495 | 0.877419 | 0.0667279 | 289 | False |
| HTRU2 | η=1 | 0.9777 | 0.9133 | 0.8354 | 0.8726 | 0.9814 | 0.9342 | 3226/26/54/274 | 0.4679 | 0.0002691 | 0.891026 | 0.065943 | 289 | False |
| SMS-TFIDF | η=0.001 | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.5729 | 0.1549 | 966/0/149/0 | 0.6534 | 0.002903 | 0 | 0.487233 | 95777 | False |
| SMS-TFIDF | η=0.01 | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9699 | 0.9006 | 966/0/149/0 | 0.6447 | 0.003165 | 0 | 0.354096 | 95777 | False |
| SMS-TFIDF | η=0.1 | 0.9713 | 0.9398 | 0.8389 | 0.8865 | 0.9911 | 0.9637 | 958/8/24/125 | 0.6827 | 0.003031 | 0.877698 | 0.0885609 | 95777 | False |
| SMS-TFIDF | η=1 | 0.9910 | 0.9929 | 0.9396 | 0.9655 | 0.9934 | 0.9849 | 965/1/9/140 | 0.6679 | 0.002885 | 0.945205 | 0.0155689 | 95777 | False |

![mlp_learning_rate_htru2_convergence.png](figures/mlp_learning_rate_htru2_convergence.png)

![mlp_learning_rate_sms_tfidf_convergence.png](figures/mlp_learning_rate_sms_tfidf_convergence.png)

![mlp_learning_rate_f1.png](figures/mlp_learning_rate_f1.png)

![mlp_learning_rate_pr_auc.png](figures/mlp_learning_rate_pr_auc.png)

## MLP — L2 regularization

Amaç fonksiyonuna (λ/2)Σ‖W‖² eklenir; güncelleme W ← (1 − ηλ)W − η∂BCE/∂W olur. Not: amaç fonksiyonu λ'ya bağlı olduğundan farklı λ'ların J değerleri doğrudan karşılaştırılamaz; yakınsama hızı karşılaştırılabilir.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | λ=0 | 0.9793 | 0.9233 | 0.8445 | 0.8822 | 0.9766 | 0.9308 | 3229/23/51/277 | 0.7587 | 0.0003687 | 0.878205 | 0.0642242 | 289 | False |
| HTRU2 | λ=1e-05 | 0.9796 | 0.9180 | 0.8537 | 0.8847 | 0.9761 | 0.9309 | 3227/25/48/280 | 0.7492 | 0.0002195 | 0.88254 | 0.0645053 | 289 | False |
| HTRU2 | λ=0.0001 | 0.9802 | 0.9269 | 0.8506 | 0.8871 | 0.9766 | 0.9311 | 3230/22/49/279 | 0.7376 | 0.0002155 | 0.88535 | 0.0666261 | 289 | False |
| HTRU2 | λ=0.001 | 0.9802 | 0.9327 | 0.8445 | 0.8864 | 0.9767 | 0.9316 | 3232/20/51/277 | 0.7073 | 0.000226 | 0.873786 | 0.0755634 | 289 | False |
| HTRU2 | λ=0.01 | 0.9785 | 0.9404 | 0.8171 | 0.8744 | 0.9706 | 0.9256 | 3235/17/60/268 | 0.7174 | 0.0002237 | 0.860927 | 0.10987 | 289 | False |
| HTRU2 | λ=0.1 | 0.9561 | 0.9942 | 0.5244 | 0.6866 | 0.9660 | 0.9051 | 3251/1/156/172 | 0.6972 | 0.0002288 | 0.713725 | 0.247607 | 289 | False |
| SMS-TFIDF | λ=0 | 0.9919 | 0.9930 | 0.9463 | 0.9691 | 0.9925 | 0.9797 | 965/1/8/141 | 1.014 | 0.002874 | 0.939597 | 0.00605909 | 95777 | False |
| SMS-TFIDF | λ=1e-05 | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9929 | 0.9802 | 966/0/7/142 | 0.879 | 0.003667 | 0.946667 | 0.00990802 | 95777 | False |
| SMS-TFIDF | λ=0.0001 | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9818 | 966/0/7/142 | 0.9151 | 0.003958 | 0.945946 | 0.0242225 | 95777 | False |
| SMS-TFIDF | λ=0.001 | 0.9892 | 0.9928 | 0.9262 | 0.9583 | 0.9935 | 0.9826 | 965/1/11/138 | 1.006 | 0.003666 | 0.945205 | 0.0720775 | 95777 | False |
| SMS-TFIDF | λ=0.01 | 0.9668 | 0.9828 | 0.7651 | 0.8604 | 0.9910 | 0.9622 | 964/2/35/114 | 1.074 | 0.003754 | 0.8125 | 0.244714 | 95777 | False |
| SMS-TFIDF | λ=0.1 | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9802 | 0.9075 | 966/0/149/0 | 1.085 | 0.002987 | 0 | 0.410663 | 95777 | False |

![mlp_l2_htru2_convergence.png](figures/mlp_l2_htru2_convergence.png)

![mlp_l2_sms_tfidf_convergence.png](figures/mlp_l2_sms_tfidf_convergence.png)

![mlp_l2_htru2_metrics.png](figures/mlp_l2_htru2_metrics.png)

![mlp_l2_sms_tfidf_metrics.png](figures/mlp_l2_sms_tfidf_metrics.png)

## MLP — optimizasyon yöntemi

Hepsi aynı epoch sayısıyla (veri üzerinden aynı sayıda geçiş). Her yöntem kendi tipik öğrenme oranıyla çalıştırıldı: Batch GD 10η, SGD η/5, Mini-Batch ve Momentum η (HTRU2 η=0.05, SMS-TFIDF η=0.2), Adam 0.001. Momentum aynı η ile mini-batch GD'nin hızlandırılmış hâlidir. İkinci grafik amaç fonksiyonunu saf eğitim süresine göre gösterir.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | Batch GD | 0.9791 | 0.9600 | 0.8049 | 0.8756 | 0.9653 | 0.9236 | 3241/11/64/264 | 0.1362 | 0.0002981 | 0.865772 | 0.082924 | 289 | False |
| HTRU2 | SGD | 0.9779 | 0.9249 | 0.8262 | 0.8728 | 0.9815 | 0.9347 | 3230/22/57/271 | 18.93 | 0.0002737 | 0.886731 | 0.0668311 | 289 | False |
| HTRU2 | Mini-Batch GD | 0.9799 | 0.9354 | 0.8384 | 0.8842 | 0.9760 | 0.9300 | 3233/19/53/275 | 0.4474 | 0.0002604 | 0.881029 | 0.0680402 | 289 | False |
| HTRU2 | Momentum | 0.9785 | 0.9254 | 0.8323 | 0.8764 | 0.9806 | 0.9342 | 3230/22/55/273 | 0.495 | 0.000275 | 0.883117 | 0.0661684 | 289 | False |
| HTRU2 | Adam | 0.9802 | 0.9269 | 0.8506 | 0.8871 | 0.9766 | 0.9311 | 3230/22/49/279 | 0.7328 | 0.0002661 | 0.88535 | 0.0666261 | 289 | False |
| SMS-TFIDF | Batch GD | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9824 | 0.9238 | 966/0/149/0 | 0.4696 | 0.003121 | 0 | 0.265007 | 95777 | False |
| SMS-TFIDF | SGD | 0.9910 | 0.9929 | 0.9396 | 0.9655 | 0.9939 | 0.9850 | 965/1/9/140 | 18.14 | 0.002881 | 0.937931 | 0.0132208 | 95777 | False |
| SMS-TFIDF | Mini-Batch GD | 0.9857 | 0.9854 | 0.9060 | 0.9441 | 0.9928 | 0.9791 | 964/2/14/135 | 0.5867 | 0.002909 | 0.931507 | 0.0498419 | 95777 | False |
| SMS-TFIDF | Momentum | 0.9910 | 0.9929 | 0.9396 | 0.9655 | 0.9935 | 0.9848 | 965/1/9/140 | 0.6717 | 0.002959 | 0.932432 | 0.014655 | 95777 | False |
| SMS-TFIDF | Adam | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9818 | 966/0/7/142 | 0.9304 | 0.003189 | 0.945946 | 0.0242225 | 95777 | False |

![mlp_optimizer_htru2_convergence.png](figures/mlp_optimizer_htru2_convergence.png)

![mlp_optimizer_sms_tfidf_convergence.png](figures/mlp_optimizer_sms_tfidf_convergence.png)

![mlp_optimizer_htru2_metrics.png](figures/mlp_optimizer_htru2_metrics.png)

![mlp_optimizer_sms_tfidf_metrics.png](figures/mlp_optimizer_sms_tfidf_metrics.png)

![mlp_optimizer_htru2_time.png](figures/mlp_optimizer_htru2_time.png)

![mlp_optimizer_sms_tfidf_time.png](figures/mlp_optimizer_sms_tfidf_time.png)

## MLP — sınıf ağırlığı

Ek deney: 'balanced' ağırlıklar w_c = n/(2·n_c) ile pulsar/spam örneklerinin kayba katkısı artırılır. Recall genellikle artar, precision düşebilir.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | ağırlıksız | 0.9802 | 0.9269 | 0.8506 | 0.8871 | 0.9766 | 0.9311 | 3230/22/49/279 | 0.8616 | 0.0003323 | 0.88535 | 0.0666261 | 289 | False |
| HTRU2 | balanced | 0.9651 | 0.7544 | 0.9177 | 0.8281 | 0.9776 | 0.9316 | 3154/98/27/301 | 0.7397 | 0.0002823 | 0.857143 | 0.151071 | 289 | False |
| SMS-TFIDF | ağırlıksız | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9818 | 966/0/7/142 | 0.9599 | 0.00294 | 0.945946 | 0.0242225 | 95777 | False |
| SMS-TFIDF | balanced | 0.9901 | 0.9726 | 0.9530 | 0.9627 | 0.9939 | 0.9820 | 962/4/7/142 | 0.8597 | 0.002893 | 0.947368 | 0.0273859 | 95777 | False |

![mlp_class_weight_htru2_convergence.png](figures/mlp_class_weight_htru2_convergence.png)

![mlp_class_weight_sms_tfidf_convergence.png](figures/mlp_class_weight_sms_tfidf_convergence.png)

![mlp_class_weight_htru2_metrics.png](figures/mlp_class_weight_htru2_metrics.png)

![mlp_class_weight_sms_tfidf_metrics.png](figures/mlp_class_weight_sms_tfidf_metrics.png)

## Pegasos — λ (regularization)

λ hem modelin karmaşıklığını hem de adım boyunu (η_t = 1/(λt)) belirler. SMS-BoW ve SMS-TFIDF çizgileri aynı grafikte olduğundan gösterim karşılaştırmasını da içerir.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | λ=1e-06 | 0.9749 | 0.9161 | 0.7988 | 0.8534 | 0.9294 | 0.8783 | 3228/24/66/262 | 0.4395 | 5.563e-05 | 0.867314 | 1.47429 | 222.437 |
| HTRU2 | λ=1e-05 | 0.9603 | 0.7279 | 0.9055 | 0.8071 | 0.9667 | 0.9205 | 3141/111/31/297 | 0.4103 | 4.225e-05 | 0.819945 | 0.278203 | 22.7568 |
| HTRU2 | λ=0.0001 | 0.9768 | 0.9455 | 0.7927 | 0.8624 | 0.9702 | 0.9181 | 3237/15/68/260 | 0.4138 | 4.42e-05 | 0.86755 | 0.0652387 | 5.40112 |
| HTRU2 | λ=0.001 | 0.9804 | 0.9542 | 0.8262 | 0.8856 | 0.9743 | 0.9324 | 3239/13/57/271 | 0.4132 | 5.548e-05 | 0.865574 | 0.0604792 | 2.57976 |
| HTRU2 | λ=0.01 | 0.9785 | 0.9665 | 0.7927 | 0.8710 | 0.9724 | 0.9301 | 3243/9/68/260 | 0.4221 | 7.342e-05 | 0.852349 | 0.073634 | 1.58056 |
| HTRU2 | λ=0.1 | 0.9701 | 0.9955 | 0.6768 | 0.8058 | 0.9736 | 0.9285 | 3251/1/106/222 | 0.4309 | 3.993e-05 | 0.802867 | 0.140657 | 1.08912 |
| SMS-BoW | λ=1e-06 | 0.9865 | 0.9653 | 0.9329 | 0.9488 | 0.9836 | 0.9736 | 961/5/10/139 | 0.9536 | 0.0008173 | 0.947368 | 0.57415 | 955.704 |
| SMS-BoW | λ=1e-05 | 0.9892 | 0.9660 | 0.9530 | 0.9595 | 0.9883 | 0.9753 | 961/5/7/142 | 0.7028 | 0.0008423 | 0.935065 | 0.0698128 | 108.37 |
| SMS-BoW | λ=0.0001 | 0.9892 | 0.9858 | 0.9329 | 0.9586 | 0.9864 | 0.9753 | 964/2/10/139 | 0.4563 | 0.0008123 | 0.952381 | 0.0120529 | 14.6606 |
| SMS-BoW | λ=0.001 | 0.9883 | 0.9928 | 0.9195 | 0.9547 | 0.9892 | 0.9798 | 965/1/12/137 | 0.4072 | 0.0008621 | 0.951049 | 0.0206033 | 5.08886 |
| SMS-BoW | λ=0.01 | 0.9857 | 0.9926 | 0.8993 | 0.9437 | 0.9886 | 0.9776 | 965/1/15/134 | 0.4621 | 0.0007825 | 0.928571 | 0.0642772 | 2.45674 |
| SMS-BoW | λ=0.1 | 0.9677 | 0.9380 | 0.8121 | 0.8705 | 0.9859 | 0.9535 | 958/8/28/121 | 0.4777 | 0.001244 | 0.854962 | 0.182349 | 1.30716 |
| SMS-TFIDF | λ=1e-06 | 0.9901 | 0.9662 | 0.9597 | 0.9630 | 0.9915 | 0.9830 | 961/5/6/143 | 0.7785 | 0.0009691 | 0.953642 | 0.0475146 | 284.77 |
| SMS-TFIDF | λ=1e-05 | 0.9928 | 1.0000 | 0.9463 | 0.9724 | 0.9936 | 0.9839 | 966/0/8/141 | 0.4885 | 0.00084 | 0.944444 | 0.0117271 | 45.4478 |
| SMS-TFIDF | λ=0.0001 | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9939 | 0.9846 | 964/2/9/140 | 0.4064 | 0.001547 | 0.944444 | 0.0250128 | 18.5162 |
| SMS-TFIDF | λ=0.001 | 0.9848 | 0.9925 | 0.8926 | 0.9399 | 0.9931 | 0.9814 | 965/1/16/133 | 0.414 | 0.001073 | 0.929577 | 0.0906665 | 9.20722 |
| SMS-TFIDF | λ=0.01 | 0.9480 | 0.9892 | 0.6174 | 0.7603 | 0.9901 | 0.9539 | 965/1/57/92 | 0.459 | 0.0009957 | 0.722689 | 0.221275 | 3.40381 |
| SMS-TFIDF | λ=0.1 | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9866 | 0.9469 | 966/0/149/0 | 0.4537 | 0.0008368 | 0 | 0.312759 | 1.04569 |

![peg_lambda_htru2_convergence.png](figures/peg_lambda_htru2_convergence.png)

![peg_lambda_sms_bow_convergence.png](figures/peg_lambda_sms_bow_convergence.png)

![peg_lambda_sms_tfidf_convergence.png](figures/peg_lambda_sms_tfidf_convergence.png)

![peg_lambda_f1.png](figures/peg_lambda_f1.png)

![peg_lambda_pr_auc.png](figures/peg_lambda_pr_auc.png)

![peg_lambda_eta.png](figures/peg_lambda_eta.png)

## Pegasos — mini-batch büyüklüğü

Aynı epoch sayısında k büyüdükçe iterasyon sayısı T = epochs·n/k azalır; alt-gradyan daha az gürültülü olur ama η_t daha yavaş küçülür.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | k=1 | 0.9768 | 0.9455 | 0.7927 | 0.8624 | 0.9702 | 0.9181 | 3237/15/68/260 | 0.4662 | 4.791e-05 | 0.86755 | 0.0652387 | 5.40112 |
| HTRU2 | k=4 | 0.9782 | 0.9464 | 0.8079 | 0.8717 | 0.9620 | 0.9023 | 3237/15/63/265 | 0.5586 | 6.721e-05 | 0.883117 | 0.0677621 | 5.28337 |
| HTRU2 | k=16 | 0.9791 | 0.9259 | 0.8384 | 0.8800 | 0.9688 | 0.9287 | 3230/22/53/275 | 0.1502 | 3.774e-05 | 0.877419 | 0.0667478 | 5.4701 |
| HTRU2 | k=64 | 0.9802 | 0.9356 | 0.8415 | 0.8860 | 0.9737 | 0.9332 | 3233/19/52/276 | 0.04509 | 3.555e-05 | 0.872964 | 0.0696177 | 5.78409 |
| HTRU2 | k=256 | 0.9777 | 0.8974 | 0.8537 | 0.8750 | 0.9623 | 0.9215 | 3220/32/48/280 | 0.01546 | 3.576e-05 | 0.88125 | 0.0889959 | 10.1241 |
| SMS-BoW | k=1 | 0.9892 | 0.9858 | 0.9329 | 0.9586 | 0.9864 | 0.9753 | 964/2/10/139 | 0.4516 | 0.001429 | 0.952381 | 0.0120529 | 14.6606 |
| SMS-BoW | k=4 | 0.9874 | 0.9655 | 0.9396 | 0.9524 | 0.9884 | 0.9808 | 961/5/9/140 | 0.4375 | 0.0008251 | 0.952381 | 0.0119055 | 14.5789 |
| SMS-BoW | k=16 | 0.9901 | 0.9792 | 0.9463 | 0.9625 | 0.9851 | 0.9752 | 963/3/8/141 | 0.193 | 0.001231 | 0.95302 | 0.0132464 | 15.539 |
| SMS-BoW | k=64 | 0.9883 | 0.9789 | 0.9329 | 0.9553 | 0.9823 | 0.9721 | 963/3/10/139 | 0.1745 | 0.001011 | 0.96 | 0.0145587 | 16.254 |
| SMS-BoW | k=256 | 0.9892 | 0.9928 | 0.9262 | 0.9583 | 0.9862 | 0.9791 | 965/1/11/138 | 0.2272 | 0.0007946 | 0.945205 | 0.0252714 | 21.9274 |
| SMS-TFIDF | k=1 | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9939 | 0.9846 | 964/2/9/140 | 0.3903 | 0.0008359 | 0.944444 | 0.0250128 | 18.5162 |
| SMS-TFIDF | k=4 | 0.9901 | 0.9726 | 0.9530 | 0.9627 | 0.9941 | 0.9849 | 962/4/7/142 | 0.4617 | 0.0008386 | 0.951724 | 0.0310758 | 18.7555 |
| SMS-TFIDF | k=16 | 0.9919 | 1.0000 | 0.9396 | 0.9689 | 0.9947 | 0.9855 | 966/0/9/140 | 0.2297 | 0.0008985 | 0.944444 | 0.0260335 | 18.9965 |
| SMS-TFIDF | k=64 | 0.9919 | 0.9930 | 0.9463 | 0.9691 | 0.9946 | 0.9861 | 965/1/8/141 | 0.2285 | 0.000834 | 0.951724 | 0.027416 | 20.1019 |
| SMS-TFIDF | k=256 | 0.9874 | 1.0000 | 0.9060 | 0.9507 | 0.9936 | 0.9837 | 966/0/14/135 | 0.3116 | 0.001027 | 0.937063 | 0.0536817 | 24.9796 |

![peg_batch_size_htru2_convergence.png](figures/peg_batch_size_htru2_convergence.png)

![peg_batch_size_sms_bow_convergence.png](figures/peg_batch_size_sms_bow_convergence.png)

![peg_batch_size_sms_tfidf_convergence.png](figures/peg_batch_size_sms_tfidf_convergence.png)

![peg_batch_size_f1.png](figures/peg_batch_size_f1.png)

![peg_batch_size_pr_auc.png](figures/peg_batch_size_pr_auc.png)

![peg_batch_size_train_time_s.png](figures/peg_batch_size_train_time_s.png)

## Pegasos — iterasyon sayısı T

k = 1 ile T ∈ {10², …, 3·10⁵}. Aynı tohumla kısa koşular uzun koşunun başlangıcı olduğundan yakınsama eğrisi yerine son değerler çizildi. 'ort.' = son yarıdaki iterasyonların ortalaması (son iterasyonun gürültüsünü azaltır).

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | T=100 | 0.7095 | 0.2335 | 0.9512 | 0.3750 | 0.9594 | 0.8988 | 2228/1024/16/312 | 0.0006511 | 4.26e-05 | 0.403042 | 21.4836 | 96 |
| HTRU2 | T=100 ort. | 0.9598 | 0.7277 | 0.8963 | 0.8033 | 0.9662 | 0.9118 | 3142/110/34/294 | 0.0009662 | 4.193e-05 | 0.821839 | 1.45624 | 59.9984 |
| HTRU2 | T=1.000 | 0.9567 | 0.7064 | 0.9024 | 0.7925 | 0.9647 | 0.8948 | 3129/123/32/296 | 0.003749 | 4.173e-05 | 0.809917 | 2.94813 | 92.4567 |
| HTRU2 | T=1.000 ort. | 0.9668 | 0.8157 | 0.8232 | 0.8194 | 0.9659 | 0.8910 | 3191/61/58/270 | 0.004884 | 4.201e-05 | 0.792793 | 1.79425 | 82.7665 |
| HTRU2 | T=10.000 | 0.9793 | 0.9349 | 0.8323 | 0.8806 | 0.9633 | 0.9202 | 3233/19/55/273 | 0.03726 | 5.835e-05 | 0.862745 | 0.199708 | 20.1891 |
| HTRU2 | T=10.000 ort. | 0.9799 | 0.9539 | 0.8201 | 0.8820 | 0.9626 | 0.9105 | 3239/13/59/269 | 0.04543 | 4.667e-05 | 0.883117 | 0.220801 | 23.2555 |
| HTRU2 | T=100.000 | 0.9788 | 0.9345 | 0.8262 | 0.8770 | 0.9631 | 0.9142 | 3233/19/57/271 | 0.3477 | 4.373e-05 | 0.883117 | 0.0685332 | 5.40366 |
| HTRU2 | T=100.000 ort. | 0.9796 | 0.9412 | 0.8293 | 0.8817 | 0.9683 | 0.9293 | 3235/17/56/272 | 0.4001 | 9.934e-05 | 0.879479 | 0.0674721 | 6.26351 |
| HTRU2 | T=300.000 | 0.9799 | 0.9476 | 0.8262 | 0.8827 | 0.9743 | 0.9329 | 3237/15/57/271 | 0.9932 | 6.139e-05 | 0.876623 | 0.0578714 | 4.14304 |
| HTRU2 | T=300.000 ort. | 0.9796 | 0.9474 | 0.8232 | 0.8809 | 0.9693 | 0.9314 | 3237/15/58/270 | 1.191 | 4.513e-05 | 0.872964 | 0.0577676 | 4.3266 |
| SMS-BoW | T=100 | 0.9058 | 0.8929 | 0.3356 | 0.4878 | 0.7477 | 0.5720 | 960/6/99/50 | 0.001635 | 0.0009907 | 0.444444 | 2.06236 | 62 |
| SMS-BoW | T=100 ort. | 0.8987 | 0.8913 | 0.2752 | 0.4205 | 0.7548 | 0.5988 | 961/5/108/41 | 0.002285 | 0.0008926 | 0.365591 | 2.38461 | 63.2966 |
| SMS-BoW | T=1.000 | 0.9076 | 0.6000 | 0.9262 | 0.7282 | 0.9586 | 0.8860 | 874/92/11/138 | 0.01266 | 0.001326 | 0.721649 | 3.30195 | 97.1 |
| SMS-BoW | T=1.000 ort. | 0.9632 | 0.8913 | 0.8255 | 0.8571 | 0.9562 | 0.8956 | 951/15/26/123 | 0.009177 | 0.0007402 | 0.808824 | 1.20251 | 59.0507 |
| SMS-BoW | T=10.000 | 0.9857 | 0.9404 | 0.9530 | 0.9467 | 0.9895 | 0.9779 | 957/9/7/142 | 0.05772 | 0.0007895 | 0.933333 | 0.264728 | 63.8933 |
| SMS-BoW | T=10.000 ort. | 0.9910 | 0.9929 | 0.9396 | 0.9655 | 0.9889 | 0.9782 | 965/1/9/140 | 0.07372 | 0.0008689 | 0.930556 | 0.336501 | 72.3505 |
| SMS-BoW | T=100.000 | 0.9883 | 1.0000 | 0.9128 | 0.9544 | 0.9880 | 0.9791 | 966/0/13/136 | 0.5564 | 0.00201 | 0.952381 | 0.0130315 | 12.7362 |
| SMS-BoW | T=100.000 ort. | 0.9874 | 0.9720 | 0.9329 | 0.9521 | 0.9867 | 0.9759 | 962/4/10/139 | 0.7073 | 0.0008318 | 0.945946 | 0.0126649 | 15.3748 |
| SMS-BoW | T=300.000 | 0.9865 | 0.9786 | 0.9195 | 0.9481 | 0.9870 | 0.9770 | 963/3/12/137 | 1.509 | 0.0008517 | 0.944444 | 0.00462504 | 8.22458 |
| SMS-BoW | T=300.000 ort. | 0.9883 | 0.9789 | 0.9329 | 0.9553 | 0.9868 | 0.9767 | 963/3/10/139 | 2.025 | 0.001015 | 0.951724 | 0.00455956 | 8.90451 |
| SMS-TFIDF | T=100 | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9648 | 0.8761 | 966/0/149/0 | 0.002115 | 0.0008288 | 0 | 4.5775 | 94 |
| SMS-TFIDF | T=100 ort. | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9609 | 0.8564 | 966/0/149/0 | 0.002247 | 0.001039 | 0 | 3.40582 | 56.3791 |
| SMS-TFIDF | T=1.000 | 0.9722 | 0.9683 | 0.8188 | 0.8873 | 0.9842 | 0.9573 | 962/4/27/122 | 0.007235 | 0.0008434 | 0.884058 | 0.568214 | 87.9467 |
| SMS-TFIDF | T=1.000 ort. | 0.9722 | 0.9683 | 0.8188 | 0.8873 | 0.9842 | 0.9572 | 962/4/27/122 | 0.01083 | 0.0009699 | 0.882353 | 0.576691 | 89.3093 |
| SMS-TFIDF | T=10.000 | 0.9892 | 1.0000 | 0.9195 | 0.9580 | 0.9924 | 0.9844 | 966/0/12/137 | 0.06028 | 0.001141 | 0.943662 | 0.0655026 | 27.8918 |
| SMS-TFIDF | T=10.000 ort. | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9935 | 0.9843 | 964/2/9/140 | 0.08461 | 0.0008681 | 0.937063 | 0.0655254 | 31.0371 |
| SMS-TFIDF | T=100.000 | 0.9910 | 0.9860 | 0.9463 | 0.9658 | 0.9936 | 0.9851 | 964/2/8/141 | 0.4836 | 0.0007992 | 0.944444 | 0.0246416 | 18.5352 |
| SMS-TFIDF | T=100.000 ort. | 0.9910 | 0.9860 | 0.9463 | 0.9658 | 0.9938 | 0.9850 | 964/2/8/141 | 0.7147 | 0.001943 | 0.944444 | 0.0244505 | 18.6389 |
| SMS-TFIDF | T=300.000 | 0.9919 | 0.9930 | 0.9463 | 0.9691 | 0.9940 | 0.9853 | 965/1/8/141 | 1.619 | 0.0009464 | 0.944444 | 0.0223938 | 18.1671 |
| SMS-TFIDF | T=300.000 ort. | 0.9910 | 0.9860 | 0.9463 | 0.9658 | 0.9937 | 0.9853 | 964/2/8/141 | 2.024 | 0.000842 | 0.944444 | 0.0222637 | 18.2396 |

![peg_iterations_f1.png](figures/peg_iterations_f1.png)

![peg_iterations_final_objective.png](figures/peg_iterations_final_objective.png)

## Pegasos — epoch sayısı

k = 32 ve epoch tabanlı örnekleme (her epoch'ta her örnek tam bir kez görülür). İterasyon deneyinden farkı: mini-batch ve tekrarsız örnekleme.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | 1 epoch | 0.9690 | 0.8834 | 0.7622 | 0.8183 | 0.9188 | 0.8495 | 3219/33/78/250 | 0.005415 | 4.394e-05 | 0.825397 | 0.335501 | 21.0204 |
| HTRU2 | 2 epoch | 0.9793 | 0.9568 | 0.8110 | 0.8779 | 0.9657 | 0.9204 | 3240/12/62/266 | 0.009754 | 6.758e-05 | 0.885993 | 0.136177 | 14.8122 |
| HTRU2 | 5 epoch | 0.9737 | 0.9795 | 0.7287 | 0.8357 | 0.9177 | 0.8600 | 3247/5/89/239 | 0.02162 | 6.43e-05 | 0.842466 | 0.0989751 | 7.12729 |
| HTRU2 | 10 epoch | 0.9777 | 0.9769 | 0.7744 | 0.8639 | 0.9623 | 0.9174 | 3246/6/74/254 | 0.04952 | 5.372e-05 | 0.85906 | 0.0648792 | 5.05662 |
| HTRU2 | 20 epoch | 0.9492 | 0.6629 | 0.9055 | 0.7655 | 0.9599 | 0.9031 | 3101/151/31/297 | 0.09388 | 4.542e-05 | 0.761155 | 0.142463 | 4.27557 |
| HTRU2 | 50 epoch | 0.9799 | 0.9604 | 0.8140 | 0.8812 | 0.9703 | 0.9272 | 3241/11/61/267 | 0.2368 | 4.337e-05 | 0.864686 | 0.0590325 | 3.76404 |
| SMS-BoW | 1 epoch | 0.9713 | 0.8589 | 0.9396 | 0.8974 | 0.9835 | 0.9553 | 943/23/9/140 | 0.0128 | 0.0009486 | 0.872727 | 1.05383 | 92.8218 |
| SMS-BoW | 2 epoch | 0.9767 | 0.8917 | 0.9396 | 0.9150 | 0.9802 | 0.9645 | 949/17/9/140 | 0.02113 | 0.001253 | 0.87013 | 0.511125 | 81.8092 |
| SMS-BoW | 5 epoch | 0.9892 | 0.9724 | 0.9463 | 0.9592 | 0.9822 | 0.9742 | 962/4/8/141 | 0.04155 | 0.0007222 | 0.938776 | 0.108123 | 45.5528 |
| SMS-BoW | 10 epoch | 0.9910 | 0.9793 | 0.9530 | 0.9660 | 0.9837 | 0.9802 | 963/3/7/142 | 0.07827 | 0.0007921 | 0.938776 | 0.0348324 | 25.6343 |
| SMS-BoW | 20 epoch | 0.9874 | 0.9720 | 0.9329 | 0.9521 | 0.9839 | 0.9762 | 962/4/10/139 | 0.1486 | 0.0008752 | 0.926174 | 0.0131389 | 15.6751 |
| SMS-BoW | 50 epoch | 0.9901 | 0.9792 | 0.9463 | 0.9625 | 0.9874 | 0.9762 | 963/3/8/141 | 0.3907 | 0.001518 | 0.966443 | 0.00692825 | 9.61805 |
| SMS-TFIDF | 1 epoch | 0.9731 | 0.9542 | 0.8389 | 0.8929 | 0.9918 | 0.9711 | 960/6/24/125 | 0.01273 | 0.00135 | 0.893617 | 0.327847 | 64.5087 |
| SMS-TFIDF | 2 epoch | 0.9767 | 0.8773 | 0.9597 | 0.9167 | 0.9930 | 0.9811 | 946/20/6/143 | 0.0197 | 0.0009469 | 0.879518 | 0.121765 | 39.7736 |
| SMS-TFIDF | 5 epoch | 0.9857 | 1.0000 | 0.8926 | 0.9433 | 0.9932 | 0.9834 | 966/0/16/133 | 0.04502 | 0.001165 | 0.914286 | 0.0700213 | 27.3306 |
| SMS-TFIDF | 10 epoch | 0.9883 | 0.9533 | 0.9597 | 0.9565 | 0.9932 | 0.9841 | 959/7/6/143 | 0.08632 | 0.0008348 | 0.928105 | 0.0448741 | 21.6991 |
| SMS-TFIDF | 20 epoch | 0.9928 | 1.0000 | 0.9463 | 0.9724 | 0.9938 | 0.9844 | 966/0/8/141 | 0.1723 | 0.0009005 | 0.944444 | 0.0274723 | 19.5567 |
| SMS-TFIDF | 50 epoch | 0.9910 | 0.9860 | 0.9463 | 0.9658 | 0.9942 | 0.9856 | 964/2/8/141 | 0.4239 | 0.0008494 | 0.937931 | 0.0233823 | 18.5963 |

![peg_epochs_f1.png](figures/peg_epochs_f1.png)

![peg_epochs_final_objective.png](figures/peg_epochs_final_objective.png)

## Pegasos — öğrenme oranı planı

Pegasos'un η_t = 1/(λt) planı; η₀/√t ve sabit adımlarla karşılaştırıldı (λ = 1e-4, projeksiyon açık). 1/(λt) başta çok büyük adım atar (t = 1'de 10⁴), hızla küçülür; güçlü konvekslikten gelen bu seçim O(1/(λT)) hızını garanti eder.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | 1/(λt) [Pegasos] | 0.9768 | 0.9455 | 0.7927 | 0.8624 | 0.9702 | 0.9181 | 3237/15/68/260 | 0.4782 | 8.334e-05 | 0.86755 | 0.0652387 | 5.40112 |
| HTRU2 | 1/√t | 0.9802 | 0.9541 | 0.8232 | 0.8838 | 0.9720 | 0.9316 | 3239/13/58/270 | 0.4608 | 4.357e-05 | 0.868421 | 0.0567416 | 2.6023 |
| HTRU2 | sabit 0.1 | 0.9791 | 0.9231 | 0.8415 | 0.8804 | 0.9705 | 0.9260 | 3229/23/52/276 | 0.4156 | 8.678e-05 | 0.864516 | 0.0646238 | 5.52381 |
| HTRU2 | sabit 0.01 | 0.9791 | 0.9567 | 0.8079 | 0.8760 | 0.9745 | 0.9311 | 3240/12/63/265 | 0.4189 | 5.095e-05 | 0.874172 | 0.0572061 | 2.96852 |
| SMS-BoW | 1/(λt) [Pegasos] | 0.9892 | 0.9858 | 0.9329 | 0.9586 | 0.9864 | 0.9753 | 964/2/10/139 | 0.4578 | 0.000833 | 0.952381 | 0.0120529 | 14.6606 |
| SMS-BoW | 1/√t | 0.9883 | 0.9789 | 0.9329 | 0.9553 | 0.9910 | 0.9796 | 963/3/10/139 | 0.4119 | 0.0007415 | 0.958333 | 0.0119048 | 6.38942 |
| SMS-BoW | sabit 0.1 | 0.9892 | 0.9790 | 0.9396 | 0.9589 | 0.9870 | 0.9771 | 963/3/9/140 | 0.3881 | 0.0008326 | 0.938776 | 0.00802783 | 11.0627 |
| SMS-BoW | sabit 0.01 | 0.9910 | 0.9860 | 0.9463 | 0.9658 | 0.9899 | 0.9825 | 964/2/8/141 | 0.4101 | 0.0008986 | 0.944444 | 0.00856212 | 5.47634 |
| SMS-TFIDF | 1/(λt) [Pegasos] | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9939 | 0.9846 | 964/2/9/140 | 0.3913 | 0.0008431 | 0.944444 | 0.0250128 | 18.5162 |
| SMS-TFIDF | 1/√t | 0.9821 | 0.9778 | 0.8859 | 0.9296 | 0.9935 | 0.9787 | 963/3/17/132 | 0.4235 | 0.001364 | 0.915493 | 0.0613999 | 8.89583 |
| SMS-TFIDF | sabit 0.1 | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9944 | 0.9850 | 964/2/9/140 | 0.3909 | 0.000787 | 0.944444 | 0.0261823 | 17.0712 |
| SMS-TFIDF | sabit 0.01 | 0.9830 | 0.9779 | 0.8926 | 0.9333 | 0.9932 | 0.9806 | 963/3/16/133 | 0.4367 | 0.0009329 | 0.923077 | 0.0524342 | 9.84055 |

![peg_lr_schedule_htru2_convergence.png](figures/peg_lr_schedule_htru2_convergence.png)

![peg_lr_schedule_sms_bow_convergence.png](figures/peg_lr_schedule_sms_bow_convergence.png)

![peg_lr_schedule_sms_tfidf_convergence.png](figures/peg_lr_schedule_sms_tfidf_convergence.png)

![peg_lr_schedule_htru2_metrics.png](figures/peg_lr_schedule_htru2_metrics.png)

![peg_lr_schedule_sms_bow_metrics.png](figures/peg_lr_schedule_sms_bow_metrics.png)

![peg_lr_schedule_sms_tfidf_metrics.png](figures/peg_lr_schedule_sms_tfidf_metrics.png)

![peg_lr_schedule_eta.png](figures/peg_lr_schedule_eta.png)

## Pegasos — projeksiyon adımı

Her λ için projeksiyon açık/kapalı. ‖w‖ grafiğinde noktalı çizgiler 1/√λ yarıçapıdır. Küçük λ'da η_t başlangıçta çok büyük olduğundan projeksiyonsuz ‖w‖ yarıçapın çok üstüne çıkar; projeksiyon bu aşımı keser. w_norm = son ‖w‖, n_projections = projeksiyonun devreye girdiği adım sayısı.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | λ=1e-05 · açık | 0.9603 | 0.7279 | 0.9055 | 0.8071 | 0.9667 | 0.9205 | 3141/111/31/297 | 0.4638 | 4.43e-05 | 0.819945 | 0.278203 | 22.7568 |
| HTRU2 | λ=1e-05 · kapalı | 0.9782 | 0.9281 | 0.8262 | 0.8742 | 0.9571 | 0.9033 | 3231/21/57/271 | 0.3315 | 4.342e-05 | 0.873786 | 0.169811 | 23.0017 |
| HTRU2 | λ=0.001 · açık | 0.9804 | 0.9542 | 0.8262 | 0.8856 | 0.9743 | 0.9324 | 3239/13/57/271 | 0.4423 | 4.431e-05 | 0.865574 | 0.0604792 | 2.57976 |
| HTRU2 | λ=0.001 · kapalı | 0.9804 | 0.9542 | 0.8262 | 0.8856 | 0.9751 | 0.9328 | 3239/13/57/271 | 0.3036 | 5.81e-05 | 0.868421 | 0.0606222 | 2.57524 |
| HTRU2 | λ=0.1 · açık | 0.9701 | 0.9955 | 0.6768 | 0.8058 | 0.9736 | 0.9285 | 3251/1/106/222 | 0.4538 | 4.104e-05 | 0.802867 | 0.140657 | 1.08912 |
| HTRU2 | λ=0.1 · kapalı | 0.9701 | 0.9955 | 0.6768 | 0.8058 | 0.9736 | 0.9285 | 3251/1/106/222 | 0.325 | 4.259e-05 | 0.802867 | 0.140652 | 1.08897 |
| SMS-BoW | λ=1e-05 · açık | 0.9892 | 0.9660 | 0.9530 | 0.9595 | 0.9883 | 0.9753 | 961/5/7/142 | 0.6872 | 0.001119 | 0.935065 | 0.0698128 | 108.37 |
| SMS-BoW | λ=1e-05 · kapalı | 0.9892 | 0.9790 | 0.9396 | 0.9589 | 0.9832 | 0.9746 | 963/3/9/140 | 0.2994 | 0.001805 | 0.945946 | 0.0649964 | 111.225 |
| SMS-BoW | λ=0.001 · açık | 0.9883 | 0.9928 | 0.9195 | 0.9547 | 0.9892 | 0.9798 | 965/1/12/137 | 0.402 | 0.001067 | 0.951049 | 0.0206033 | 5.08886 |
| SMS-BoW | λ=0.001 · kapalı | 0.9865 | 0.9855 | 0.9128 | 0.9477 | 0.9883 | 0.9787 | 964/2/13/136 | 0.3294 | 0.001012 | 0.951049 | 0.0210324 | 5.09128 |
| SMS-BoW | λ=0.1 · açık | 0.9677 | 0.9380 | 0.8121 | 0.8705 | 0.9859 | 0.9535 | 958/8/28/121 | 0.4386 | 0.0007647 | 0.854962 | 0.182349 | 1.30716 |
| SMS-BoW | λ=0.1 · kapalı | 0.9677 | 0.9380 | 0.8121 | 0.8705 | 0.9859 | 0.9535 | 958/8/28/121 | 0.3521 | 0.00195 | 0.854962 | 0.182352 | 1.30718 |
| SMS-TFIDF | λ=1e-05 · açık | 0.9928 | 1.0000 | 0.9463 | 0.9724 | 0.9936 | 0.9839 | 966/0/8/141 | 0.4857 | 0.0008348 | 0.944444 | 0.0117271 | 45.4478 |
| SMS-TFIDF | λ=1e-05 · kapalı | 0.9910 | 0.9860 | 0.9463 | 0.9658 | 0.9925 | 0.9835 | 964/2/8/141 | 0.3048 | 0.0009954 | 0.932432 | 0.0119337 | 45.7368 |
| SMS-TFIDF | λ=0.001 · açık | 0.9848 | 0.9925 | 0.8926 | 0.9399 | 0.9931 | 0.9814 | 965/1/16/133 | 0.4213 | 0.0008583 | 0.929577 | 0.0906665 | 9.20722 |
| SMS-TFIDF | λ=0.001 · kapalı | 0.9848 | 0.9925 | 0.8926 | 0.9399 | 0.9931 | 0.9814 | 965/1/16/133 | 0.3278 | 0.001096 | 0.929577 | 0.0904326 | 9.21053 |
| SMS-TFIDF | λ=0.1 · açık | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9866 | 0.9469 | 966/0/149/0 | 0.4701 | 0.001036 | 0 | 0.312759 | 1.04569 |
| SMS-TFIDF | λ=0.1 · kapalı | 0.8664 | 0.0000 | 0.0000 | 0.0000 | 0.9865 | 0.9469 | 966/0/149/0 | 0.3725 | 0.0008441 | 0 | 0.312759 | 1.04566 |

![peg_projection_htru2_convergence.png](figures/peg_projection_htru2_convergence.png)

![peg_projection_sms_bow_convergence.png](figures/peg_projection_sms_bow_convergence.png)

![peg_projection_sms_tfidf_convergence.png](figures/peg_projection_sms_tfidf_convergence.png)

![peg_projection_htru2_metrics.png](figures/peg_projection_htru2_metrics.png)

![peg_projection_sms_bow_metrics.png](figures/peg_projection_sms_bow_metrics.png)

![peg_projection_sms_tfidf_metrics.png](figures/peg_projection_sms_tfidf_metrics.png)

![peg_projection_htru2_wnorm.png](figures/peg_projection_htru2_wnorm.png)

![peg_projection_sms_bow_wnorm.png](figures/peg_projection_sms_bow_wnorm.png)

![peg_projection_sms_tfidf_wnorm.png](figures/peg_projection_sms_tfidf_wnorm.png)

## Pegasos — sınıf ağırlığı

Ek deney: hinge kaybı c_i = n/(2·n_c) ile ağırlıklandırıldı (projeksiyon yarıçapı √(mean(c)/λ) olarak güncellenir).

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTRU2 | ağırlıksız | 0.9768 | 0.9455 | 0.7927 | 0.8624 | 0.9702 | 0.9181 | 3237/15/68/260 | 0.4829 | 5.254e-05 | 0.86755 | 0.0652387 | 5.40112 |
| HTRU2 | balanced | 0.9087 | 0.5008 | 0.9238 | 0.6495 | 0.9588 | 0.9003 | 2950/302/25/303 | 0.4106 | 4.218e-05 | 0.669584 | 0.318884 | 8.74298 |
| SMS-BoW | ağırlıksız | 0.9892 | 0.9858 | 0.9329 | 0.9586 | 0.9864 | 0.9753 | 964/2/10/139 | 0.4826 | 0.0008479 | 0.952381 | 0.0120529 | 14.6606 |
| SMS-BoW | balanced | 0.9839 | 0.9456 | 0.9329 | 0.9392 | 0.9818 | 0.9701 | 958/8/10/139 | 0.4778 | 0.0008633 | 0.934211 | 0.0312984 | 23.1619 |
| SMS-TFIDF | ağırlıksız | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9939 | 0.9846 | 964/2/9/140 | 0.4037 | 0.0008329 | 0.944444 | 0.0250128 | 18.5162 |
| SMS-TFIDF | balanced | 0.9874 | 0.9470 | 0.9597 | 0.9533 | 0.9935 | 0.9845 | 958/8/6/143 | 0.405 | 0.001167 | 0.928105 | 0.0346826 | 22.2618 |

![peg_class_weight_htru2_convergence.png](figures/peg_class_weight_htru2_convergence.png)

![peg_class_weight_sms_bow_convergence.png](figures/peg_class_weight_sms_bow_convergence.png)

![peg_class_weight_sms_tfidf_convergence.png](figures/peg_class_weight_sms_tfidf_convergence.png)

![peg_class_weight_htru2_metrics.png](figures/peg_class_weight_htru2_metrics.png)

![peg_class_weight_sms_bow_metrics.png](figures/peg_class_weight_sms_bow_metrics.png)

![peg_class_weight_sms_tfidf_metrics.png](figures/peg_class_weight_sms_tfidf_metrics.png)

## SMS — BoW vs TF-IDF

Aynı bölme ve aynı sözlük (2991 terim, seyreklik %99.59). BoW ham terim sayımları, TF-IDF ise idf ağırlıklı ve L2 normalize vektörlerdir. Pegasos'un λ taramasında da iki gösterim ayrı çizgilerdir.

| dataset | config | accuracy | precision | recall | f1 | roc_auc | pr_auc | CM (TN/FP/FN/TP) | train_time_s | predict_time_s | val_f1 | final_objective | w_norm | n_params | diverged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMS-BoW | MLP · BoW | 0.9892 | 0.9858 | 0.9329 | 0.9586 | 0.9848 | 0.9725 | 964/2/10/139 | 1.165 | 0.003969 | 0.965517 | 0.00902602 | – | 95777 | False |
| SMS-TFIDF | MLP · TFIDF | 0.9937 | 1.0000 | 0.9530 | 0.9759 | 0.9930 | 0.9818 | 966/0/7/142 | 0.9797 | 0.003244 | 0.945946 | 0.0242225 | – | 95777 | False |
| SMS-BoW | Pegasos · BoW | 0.9892 | 0.9858 | 0.9329 | 0.9586 | 0.9864 | 0.9753 | 964/2/10/139 | 0.45 | 0.0008311 | 0.952381 | 0.0120529 | 14.6606 | – | – |
| SMS-TFIDF | Pegasos · TFIDF | 0.9901 | 0.9859 | 0.9396 | 0.9622 | 0.9939 | 0.9846 | 964/2/9/140 | 0.3949 | 0.0008355 | 0.944444 | 0.0250128 | 18.5162 | – | – |

![sms_representation_metrics.png](figures/sms_representation_metrics.png)

