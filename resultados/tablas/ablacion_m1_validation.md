# Ablación del preprocesado: m1, split validation

Hiperparámetros por defecto. Métricas por imagen (media ± desviación), PR-AUC y ROC-AUC globales sobre el mapa de puntuación.

| config | descripcion | f1 | iou | mcc | precision | recall | pr_auc | roc_auc | f1_amarilla | f1_roja | tiempo_medio_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | Sin preprocesado (RGB crudo / gris estándar) | 0.144 ± 0.090 | 0.080 ± 0.051 | 0.142 ± 0.076 | 0.083 ± 0.053 | 0.691 ± 0.201 | 0.128 | 0.752 | 0.206 | 0.030 | 0.002 |
| P1 | Gaussiano | 0.146 ± 0.093 | 0.081 ± 0.053 | 0.142 ± 0.085 | 0.084 ± 0.055 | 0.650 ± 0.244 | 0.119 | 0.762 | 0.210 | 0.026 | 0.002 |
| P2 | Mediana | 0.142 ± 0.091 | 0.079 ± 0.052 | 0.135 ± 0.082 | 0.082 ± 0.054 | 0.623 ± 0.247 | 0.119 | 0.759 | 0.206 | 0.025 | 0.003 |
| P3 | Bilateral | 0.142 ± 0.088 | 0.079 ± 0.050 | 0.139 ± 0.073 | 0.081 ± 0.052 | 0.687 ± 0.204 | 0.124 | 0.753 | 0.202 | 0.030 | 0.012 |
| PK | Kalman por filas y columnas | 0.153 ± 0.106 | 0.086 ± 0.061 | 0.143 ± 0.107 | 0.090 ± 0.063 | 0.566 ± 0.301 | 0.097 | 0.763 | 0.227 | 0.016 | 0.026 |
| P4 | Bilateral + CLAHE(L*) | 0.128 ± 0.083 | 0.070 ± 0.047 | 0.119 ± 0.064 | 0.072 ± 0.048 | 0.751 ± 0.130 | 0.131 | 0.725 | 0.183 | 0.025 | 0.015 |
| P5 | Bilateral + CLAHE + Lab + gris de manzana (Cr + 255 − Cb)/2 | 0.151 ± 0.104 | 0.085 ± 0.061 | 0.173 ± 0.094 | 0.086 ± 0.062 | 0.945 ± 0.052 | 0.615 | 0.895 | 0.220 | 0.023 | 0.013 |
| P6 | Bilateral + CLAHE + Lab + retroproyección Cr–Cb | 0.366 ± 0.239 | 0.248 ± 0.172 | 0.385 ± 0.203 | 0.291 ± 0.219 | 0.822 ± 0.126 | 0.622 | 0.908 | 0.529 | 0.064 | 0.016 |

Mejor configuración por F1: **P6** (Bilateral + CLAHE + Lab + retroproyección Cr–Cb).
