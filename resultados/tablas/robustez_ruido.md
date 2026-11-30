# Robustez al ruido sintético (validación)

F1 por imagen (media ± desviación) de la cadena filtro → gris de manzana → umbral fijo 159 (calibrado en train) → postprocesado, con cada filtro en sus parámetros por defecto.

| ruido | ninguno | media | gaussiano | mediana | bilateral | kalman |
|---|---|---|---|---|---|---|
| sin ruido | 0.581 ± 0.145 | 0.589 ± 0.135 | 0.590 ± 0.133 | 0.581 ± 0.146 | 0.581 ± 0.141 | 0.582 ± 0.125 |
| sal y pimienta 2 % | 0.581 ± 0.140 | 0.587 ± 0.132 | 0.588 ± 0.131 | 0.581 ± 0.146 | 0.579 ± 0.138 | 0.573 ± 0.129 |
| sal y pimienta 5 % | 0.575 ± 0.136 | 0.582 ± 0.124 | 0.582 ± 0.125 | 0.581 ± 0.146 | 0.574 ± 0.130 | 0.552 ± 0.132 |
| gaussiano σ=15 | 0.583 ± 0.125 | 0.583 ± 0.133 | 0.583 ± 0.132 | 0.579 ± 0.141 | 0.575 ± 0.140 | 0.573 ± 0.126 |
| gaussiano σ=30 | 0.545 ± 0.115 | 0.569 ± 0.131 | 0.566 ± 0.135 | 0.563 ± 0.144 | 0.557 ± 0.123 | 0.558 ± 0.127 |
