"""Ejecuta el flujo completo en orden. Uso: python run_all.py [--sin-carga]  (la etapa 1 es la más lenta).
Al final corre las pruebas: python -m pytest -q tests"""
import subprocess, sys
etapas = ["01_cargar_microdatos.py", "02_armonizar_y_calidad.py", "03_series_semanales.py", "04_figuras.py",
          "05_variables.py", "06_validacion.py", "07_evaluacion.py", "08_anomalias.py", "09_exportar_parquet.py", "10_datos_tablero.py", "11_contrastes.py", "12_figuras_resultados.py"]
if "--sin-carga" in sys.argv:
    etapas = etapas[1:]
for e in etapas:
    print("==>", e, flush=True)
    subprocess.run([sys.executable, e], check=True)

subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], check=True)
