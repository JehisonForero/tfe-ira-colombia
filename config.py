"""Configuración común. Las rutas se pueden sobrescribir con variables de entorno.

TFE_DATOS   carpeta con Datos_AAAA_995.xlsx (microdatos del evento 995, Portal Sivigila 4.0)
TFE_CACHE   carpeta para archivos intermedios (no se versiona; puede contener datos de prestadores)
TFE_SALIDAS carpeta de resultados agregados (CSV, JSON y figuras)
"""
import os
from pathlib import Path

AQUI = Path(__file__).resolve().parent
DATOS = Path(os.environ.get("TFE_DATOS", AQUI.parent / "Datos"))
CACHE = Path(os.environ.get("TFE_CACHE", AQUI / "cache"))
SALIDAS = Path(os.environ.get("TFE_SALIDAS", AQUI / "salidas"))
ANIOS = range(2020, 2026)

# Columnas de contacto personal del notificador: se descartan en la ingesta (Ley 1581 de 2012,
# principio de finalidad). No se usan en ninguna etapa del análisis.
COLUMNAS_PII = ["cargo", "correo", "diligencia", "telefono"]

# Distritos que el archivo reporta como "departamento" y su departamento DIVIPOLA.
DISTRITOS = {"BARRANQUILLA": "ATLANTICO", "CARTAGENA": "BOLIVAR", "STA MARTA D.E.": "MAGDALENA",
             "BUENAVENTURA": "VALLE", "CALI": "VALLE"}
COD_DEP_DISTRITO = {"BARRANQUILLA": "08", "CARTAGENA": "13", "STA MARTA D.E.": "47",
                    "BUENAVENTURA": "76", "CALI": "76"}

for c in (CACHE, SALIDAS):
    c.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Parámetros del modelado (Capítulo 5, secciones 5.4 a 5.6). Todos son PROVISIONALES
# hasta que se ratifiquen tras el análisis exploratorio; no se ajustaron mirando resultados.
# ---------------------------------------------------------------------------
HORIZONTES = (1, 2, 4)                       # semanas
SEMILLA = 42
REZAGO_ANUAL = 52                            # semanas, sobre índice semanal continuo (hay años de 53 semanas)
BLOQUES_PRUEBA = (2023, 2024, 2025)          # Tabla 21
PRIMER_ANIO_SIN_COVID = 2022                 # entrenamiento "sin 2020-2021" (Tabla 21)
REAJUSTE_CADA = 13                           # semanas; 52 reproduce bloques anuales sin reentrenar
MODELOS_RF = dict(n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=2)
MODELOS_HGB = dict(max_iter=300, learning_rate=0.05, max_depth=4, min_samples_leaf=20, l2_regularization=1.0)
SARIMA_ORDEN, SARIMA_ESTACIONAL = (1, 0, 0), (1, 0, 0, 52)
MIN_OBS_SARIMA = 104                         # dos temporadas completas
# Anomalías
Q_UMBRAL_RESIDUO = 0.975                     # cuantil de residuos estandarizados (sensibilidad: 0,95 y 0,99)
CANAL_PERCENTIL = 90                         # límite superior del canal endémico
EARS_BASE, EARS_GUARDA, EARS_K = 8, 2, 3.0   # EARS C1/C2 (semanal)
CUSUM_K, CUSUM_H = 1.0, 2.0

# Códigos DIVIPOLA de departamento (33 unidades: 32 departamentos y Bogotá, D. C.)
DEPARTAMENTOS = {
    "AMAZONAS": ("91", "Amazonas"), "ANTIOQUIA": ("05", "Antioquia"), "ARAUCA": ("81", "Arauca"),
    "ATLANTICO": ("08", "Atlántico"), "BOGOTA": ("11", "Bogotá, D. C."), "BOLIVAR": ("13", "Bolívar"),
    "BOYACA": ("15", "Boyacá"), "CALDAS": ("17", "Caldas"), "CAQUETA": ("18", "Caquetá"),
    "CASANARE": ("85", "Casanare"), "CAUCA": ("19", "Cauca"), "CESAR": ("20", "Cesar"),
    "CHOCO": ("27", "Chocó"), "CORDOBA": ("23", "Córdoba"), "CUNDINAMARCA": ("25", "Cundinamarca"),
    "GUAINIA": ("94", "Guainía"), "GUAJIRA": ("44", "La Guajira"), "GUAVIARE": ("95", "Guaviare"),
    "HUILA": ("41", "Huila"), "MAGDALENA": ("47", "Magdalena"), "META": ("50", "Meta"),
    "NARIÑO": ("52", "Nariño"), "NORTE SANTANDER": ("54", "Norte de Santander"), "PUTUMAYO": ("86", "Putumayo"),
    "QUINDIO": ("63", "Quindío"), "RISARALDA": ("66", "Risaralda"), "SAN ANDRES": ("88", "San Andrés y Providencia"),
    "SANTANDER": ("68", "Santander"), "SUCRE": ("70", "Sucre"), "TOLIMA": ("73", "Tolima"),
    "VALLE": ("76", "Valle del Cauca"), "VAUPES": ("97", "Vaupés"), "VICHADA": ("99", "Vichada"),
}
PARQUET = SALIDAS / "parquet"
LOGS = SALIDAS / "log"
for c in (PARQUET, LOGS):
    c.mkdir(parents=True, exist_ok=True)
