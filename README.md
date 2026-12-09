# Código del TFE: pipeline de datos, validación de modelos y alertas (evento 995 de SIVIGILA, 2020-2025)

Etapas 1 a 4: análisis exploratorio y de calidad (cifras y Figuras 2 y 3 del Capítulo 5).
Etapas 5 a 9: variables sin fuga de información, validación de origen móvil, métricas, alertas y exportación a tablas Parquet versionadas.
Los resultados de validación usan reglas y parámetros PROVISIONALES (ver `config.py`); no son desempeño en producción.

## Contenido
| Archivo | Función |
|---|---|
| `config.py` | Rutas, años, columnas de contacto que se descartan y mapeo de distritos |
| `01_cargar_microdatos.py` | Lee los Excel anuales y los guarda como archivos intermedios |
| `02_armonizar_y_calidad.py` | Indicadores de calidad por año, asignación de departamento y marcación de filas excluidas |
| `03_series_semanales.py` | Regla de duplicados y series semanales (nacional y por departamento) |
| `04_figuras.py` | Figuras 2 y 3 |
| `05_variables.py` | Matriz de variables por departamento, origen y horizonte (1, 2 y 4 semanas) |
| `06_validacion.py` | Validación de origen móvil: ingenuo estacional, SARIMA, Random Forest y Gradient Boosting, con y sin 2020-2021 |
| `07_evaluacion.py` | MAE, RMSE, MASE, mejora frente a la mejor referencia e importancia de variables |
| `08_anomalias.py` | Alertas por residuo del modelo, canal endémico, EARS C1/C2 y CUSUM; concordancia entre métodos |
| `09_exportar_parquet.py` | Tablas Parquet versionadas (modelo en estrella) y manifiesto |
| `10_datos_tablero.py` | Genera `tablero/data.json` para el tablero web |
| `11_contrastes.py` | Persistencia, contrastes tipo Diebold-Mariano, MAE por departamento y comparación 2024-2025 |
| `12_figuras_resultados.py` | Figuras 9, 10 y 11 del Capítulo 6 |
| `tablero/` | Tablero web (abrir `index.html` con un servidor local, p. ej. `python -m http.server`) |
| `utiles.py` | Registro (log) de cada ejecución, calendario epidemiológico y Semana Santa |
| `tests/` | Siete pruebas: anti-fuga, esquema y orden temporal (`python -m pytest -q tests`) |
| `run_all.py` | Ejecuta todas las etapas y las pruebas (`--sin-carga` omite la etapa 1) |
| `salidas/` | Resultados agregados (CSV, JSON) y figuras |

## Requisitos
Python 3.13; `pandas`, `numpy`, `matplotlib`, `openpyxl`, `scikit-learn` 1.9.1, `statsmodels` 0.15.0, `pyarrow` 26.0.1, `joblib`, `pytest` (`pip install -r requirements.txt`).

## Cómo ejecutarlo
1. Descargar del Portal Sivigila 4.0 los archivos del evento 995 de 2020 a 2025 y guardarlos como `Datos_AAAA_995.xlsx` en una carpeta.
2. Definir la ruta: `TFE_DATOS` (carpeta de los Excel). Opcionales: `TFE_CACHE` (intermedios) y `TFE_SALIDAS` (resultados).
3. `python run_all.py`

## Datos personales
Los archivos de 2020, 2021, 2022 y 2025 incluyen columnas de contacto del personal que diligencia el reporte (`cargo`, `correo`, `diligencia`, `telefono`).
El código las descarta en la ingesta y esta carpeta no incluye los microdatos, solo resultados agregados por semana, departamento y año.

## Reglas provisionales
- Exclusión de filas: sin departamento, semana 53 en 2021, total de consultas en cero, IRA mayor que el total.
- Duplicados (año, código de prestador, sede, semana): se conserva el de fecha de ajuste (`fec_aju`) más reciente.
- Proporción = suma de `tot_iraext` / suma de `tot_exturg` × 100 (no es el promedio de proporciones de las sedes).
Estas reglas siguen siendo provisionales hasta validarlas con el diccionario de datos del INS.

## Trazabilidad
| Elemento del documento | Script | Resultado |
|---|---|---|
| Tablas 17 y 18 | `02`, `03` | `calidad_por_anio.json`, `serie_nacional_semanal.csv` |
| Tabla 19 | `05` | `matriz_variables.parquet` |
| Tabla 20 | `06` | `predicciones_validacion.parquet` |
| Tablas 21 a 24 | `07` | `metricas_validacion.csv`, `mejora_vs_referencia.csv` |
| Tablas 25 a 28 | `11` | `contrastes_modelos.csv`, `mae_departamento.csv`, `persistencia.csv` |
| Tabla 29 | `07` | `importancia_variables.csv` |
| Tablas 30 y 31 | `08` | `concordancia_alertas.csv`, `sensibilidad_umbral_residuo.csv` |
| Figura 2 | `04` | `serie_nacional_semanal.csv` |
| Figura 3 | `04` | `proporcion_departamento_anio.csv` |
| Figuras 4 a 8 | `10` | `tablero/index.html`, `tablero/data.json` |
| Figuras 9 a 11 | `12` | `Figura_resultados_*.png` |

## Decisiones metodológicas y limitaciones
- **Entrenamiento "sin 2020-2021":** solo se excluyen como objetivo de entrenamiento; 2020-2021 sigue disponible como historia para los rezagos (si no, el rezago anual sería imposible en 2022 y 2023).
- **Reentrenamiento:** cada 13 semanas con ventana expansiva (la Tabla 20 describe bloques anuales); `REAJUSTE_CADA = 52` reproduce bloques anuales.
- **SARIMA:** (1,0,0)(1,0,0)_52 fijo; no se estima con menos de 104 observaciones, por lo que no hay SARIMA para 2023 en la configuración sin 2020-2021.
- **Gradient Boosting:** `HistGradientBoostingRegressor` de scikit-learn.
- **Sin conjunto de prueba independiente:** los tres bloques sirven para comparar y elegir.
- **Datos consolidados:** no se modela el retraso real de notificación.
- **Plausibilidad con IRAG Inusitado (evento 348):** pendiente; los archivos de ese evento no están en la carpeta de datos.

## Tablas Parquet versionadas
`salidas/parquet/actual/` contiene la versión más reciente; cada ejecución de la etapa 9 crea una carpeta en `salidas/parquet/versiones/` con su `manifiesto.json` (hash de la entrada, parámetros y filas por tabla).
Relaciones: `hecho_*[cod_dep]` con `dim_departamento[cod_dep]` y `hecho_*[t]` con `dim_semana[t]`.
