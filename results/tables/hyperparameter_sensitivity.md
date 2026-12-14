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
