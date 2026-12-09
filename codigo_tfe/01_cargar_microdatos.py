"""Etapa 1. Lee los Excel anuales del evento 995 y los guarda como archivos intermedios (pickle).

Uso: python 01_cargar_microdatos.py [año ...]      (sin argumentos procesa 2020-2025)
Entrada : DATOS/Datos_AAAA_995.xlsx
Salida  : CACHE/dAAAA.pkl
Nota    : el archivo de 2021 trae un desfase en el encabezado (columnas 'Unnamed: n'); se usa la
          primera fila de datos como encabezado.
"""
import sys
import pandas as pd
from config import DATOS, CACHE, ANIOS


def cargar(anio: int) -> pd.DataFrame:
    d = pd.read_excel(DATOS / f"Datos_{anio}_995.xlsx", engine="openpyxl")
    if any(str(c).startswith("Unnamed") for c in d.columns[:5]):
        d.columns = d.iloc[0].astype(str).str.strip()
        d = d.iloc[1:].reset_index(drop=True)
    return d


if __name__ == "__main__":
    anios = [int(a) for a in sys.argv[1:]] or list(ANIOS)
    for a in anios:
        df = cargar(a)
        df.to_pickle(CACHE / f"d{a}.pkl")
        print(a, df.shape, flush=True)
