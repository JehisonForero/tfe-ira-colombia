"""Pruebas anti-fuga: cambiar los valores futuros no debe alterar las variables de un origen anterior."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SALIDAS
from importlib import import_module

M05 = import_module("05_variables")
COLS = ["p_t", "p_t1", "p_t2", "p_t3", "media2", "media4", "p_anio_previo"]


def _serie():
    return pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")


def test_variables_no_dependen_del_futuro():
    s = _serie()
    base = M05.construir_matriz(s)
    t0 = 200                                    # origen de referencia
    cal = M05.calendario(s)
    futuro = cal[cal.t > t0][["año_f", "semana"]]
    s2 = s.merge(futuro.assign(f=1), how="left", on=["año_f", "semana"])
    rng = np.random.default_rng(0)
    s2.loc[s2.f == 1, "p"] = rng.uniform(0, 50, int((s2.f == 1).sum()))   # futuro arbitrario
    mod = M05.construir_matriz(s2.drop(columns="f"))
    a = base[base.t_origen <= t0].sort_values(["dep", "horizonte", "t_origen"])[COLS].to_numpy()
    b = mod[mod.t_origen <= t0].sort_values(["dep", "horizonte", "t_origen"])[COLS].to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_objetivo_es_la_proporcion_h_semanas_despues():
    s = _serie()
    M = M05.construir_matriz(s)
    cal = M05.calendario(s)
    s = s.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"])
    for dep in ("ANTIOQUIA", "VAUPES"):
        p = s[s.dep == dep].set_index("t").p
        for h in (1, 2, 4):
            m = M[(M.dep == dep) & (M.horizonte == h) & M.y.notna()]
            assert np.allclose(m.y.to_numpy(), p.loc[m.t_objetivo].to_numpy())


def test_rezago_anual_apunta_52_semanas_antes_del_objetivo():
    s = _serie()
    M = M05.construir_matriz(s)
    cal = M05.calendario(s)
    s = s.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"])
    p = s[s.dep == "BOGOTA"].set_index("t").p
    m = M[(M.dep == "BOGOTA") & (M.horizonte == 4) & M.p_anio_previo.notna()]
    assert np.allclose(m.p_anio_previo.to_numpy(), p.loc[m.t_objetivo - 52].to_numpy())


def test_horizonte_no_supera_el_rezago_anual():
    assert max(M05.HORIZONTES) <= M05.REZAGO_ANUAL
