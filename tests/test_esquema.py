"""Pruebas de esquema y de coherencia de la serie agregada y de las predicciones de validación."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SALIDAS, PARQUET, DEPARTAMENTOS, HORIZONTES, BLOQUES_PRUEBA


def test_serie_completa_y_valida():
    s = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
    assert set(s.dep) == set(DEPARTAMENTOS)                     # 33 unidades territoriales
    assert not s.duplicated(["año_f", "semana", "dep"]).any()
    assert (s.tot > 0).all() and (s.ira <= s.tot).all() and (s.ira >= 0).all()
    assert s.groupby("año_f").semana.max().to_dict() == {2020: 53, 2021: 52, 2022: 52, 2023: 52, 2024: 52, 2025: 53}
    assert np.allclose(s.p, 100 * s.ira / s.tot)


def test_predicciones_respetan_el_orden_temporal():
    p = pd.read_parquet(PARQUET / "predicciones_validacion.parquet")
    assert (p.t_objetivo == p.t_origen + p.horizonte).all()
    assert (p.tc <= p.t_origen).all()                           # el reajuste nunca es posterior al origen
    assert set(p.horizonte) == set(HORIZONTES) and set(p.bloque) == set(BLOQUES_PRUEBA)
    assert set(p.config) == {"con_2020_2021", "sin_2020_2021"}


def test_mismo_conjunto_de_filas_en_todos_los_modelos():
    p = pd.read_parquet(PARQUET / "predicciones_validacion.parquet")
    n = p.groupby(["config", "bloque", "horizonte", "modelo"]).size().unstack("modelo")
    assert (n.nunique(axis=1) == 1).all()
