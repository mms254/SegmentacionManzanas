# Evaluación en el test externo

Cada modelo se reconstruyó con el mejor E4 guardado en Optuna y se reentrenó con las 100 imágenes de desarrollo. Las 30 imágenes de test no se usaron para entrenar ni ajustar hiperparámetros.

La variedad se asignó solo para el desglose de métricas mediante la mediana de a* de Lab en los píxeles de manzana de la máscara. La frontera, calculada con desarrollo, fue a*=120.0 (máximo amarillo=113.0; mínimo rojo=127.0). Esta etiqueta no se entrega al modelo.

Las métricas de test se calculan agrupando los píxeles/objetos de las 30 imágenes; no son una media de pliegues.

| modelo | f1_cv_e4 | f1_test | diferencia_f1_test_cv | precision | recall | f1_obj | precision_obj | recall_obj | mae_conteo | hausdorff | tiempo_medio_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M3_gmm | 0.708 | 0.520 | -0.188 | 0.663 | 0.428 | 0.204 | 0.208 | 0.201 | 23.533 | 7.781 | 0.237 |
| M2_kmeans | 0.665 | 0.509 | -0.156 | 0.577 | 0.455 | 0.215 | 0.220 | 0.210 | 15.467 | 8.140 | 0.304 |
| M6_svm | 0.733 | 0.478 | -0.255 | 0.656 | 0.376 | 0.166 | 0.204 | 0.141 | 25.167 | 9.174 | 0.303 |
| M7_random_forest | 0.756 | 0.439 | -0.317 | 0.610 | 0.343 | 0.203 | 0.244 | 0.173 | 30.367 | 8.962 | 5.605 |
| M4_meanshift | 0.683 | 0.438 | -0.245 | 0.649 | 0.331 | 0.189 | 0.227 | 0.162 | 26.267 | 8.131 | 3.689 |
| M5_knn | 0.749 | 0.431 | -0.318 | 0.675 | 0.317 | 0.242 | 0.377 | 0.178 | 30.900 | 8.230 | 2.456 |
| M1_umbralizacion | 0.675 | 0.406 | -0.269 | 0.637 | 0.298 | 0.214 | 0.280 | 0.173 | 30.267 | 7.694 | 0.019 |


No se deben cambiar modelos ni hiperparámetros a partir de estos resultados; hacerlo convertiría el test en otro conjunto de validación.
