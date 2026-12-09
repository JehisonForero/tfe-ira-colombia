"""Etapa 5. Matriz de variables por departamento, semana de origen y horizonte (1, 2 y 4 semanas).

Entrada : SALIDAS/serie_departamento_semanal.csv  (etapa 3)
Salida  : SALIDAS/parquet/matriz_variables.parquet  (una fila por departamento, origen t y horizonte h)
Regla anti-fuga: toda variable de la fila (origen t, horizonte h) usa solo información de semanas <= t,
excepto las variables de calendario de la semana objetivo (t+h), que se conocen de antemano (la fecha de
Semana Santa y el fin de año no dependen de los datos). El rezago anual usa la semana t+h-52, que ya está
observada en t porque h <= 52.
Limitación declarada: se usan los valores consolidados (con los ajustes posteriores, fec_aju). No se modela
el retraso real de notificación; la predicción en tiempo real vería datos provisionales.
Columnas: observadas = p (calculada de tot_iraext/tot_exturg); derivadas = rezagos, medias, calendario.
"""
import numpy as np
import pandas as pd
from config import SALIDAS, PARQUET, HORIZONTES, REZAGO_ANUAL, DEPARTAMENTOS
from utiles import calendario, registro

log = registro("05_variables")


def construir_matriz(serie: pd.DataFrame) -> pd.DataFrame:
    cal = calendario(serie)
    s = serie.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"]).sort_values(["dep", "t"])
    deps = sorted(s.dep.unique())
    P = s.pivot(index="t", columns="dep", values="p")[deps]            # filas = t, columnas = departamento
    assert P.index.is_monotonic_increasing and not P.isna().any().any(), "panel incompleto"
    filas = []
    for h in HORIZONTES:
        base = pd.DataFrame({"t": P.index})
        for j, dep in enumerate(deps):
            y = P[dep]
            d = pd.DataFrame({
                "dep": dep, "cod_dep": j, "t_origen": y.index, "horizonte": h,
                "p_t": y.values, "p_t1": y.shift(1).values, "p_t2": y.shift(2).values, "p_t3": y.shift(3).values,
                "media2": y.rolling(2).mean().values, "media4": y.rolling(4).mean().values,
                "p_anio_previo": y.shift(REZAGO_ANUAL - h).values,      # valor en t+h-52, visto desde t
                "t_objetivo": y.index + h,
                "y": y.shift(-h).values,                                 # objetivo: proporción en t+h
            })
            filas.append(d)
    M = pd.concat(filas, ignore_index=True)
    c = cal.set_index("t")
    obj = c.reindex(M.t_objetivo.values)
    M["año_objetivo"] = obj.año_f.values
    M["semana_objetivo"] = obj.semana.values
    for k in ("sen_sem", "cos_sem", "fin_anio", "semana_santa"):
        M[k] = obj[k].values
    M["año_origen"] = c.reindex(M.t_origen.values).año_f.values
    return M


if __name__ == "__main__":
    serie = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
    assert set(serie.dep) == set(DEPARTAMENTOS), "unidades territoriales inesperadas"
    M = construir_matriz(serie)
    M.to_parquet(PARQUET / "matriz_variables.parquet", index=False)
    log.info("filas: %d | sin objetivo (origen en las últimas semanas): %d | sin rezago anual: %d",
             len(M), M.y.isna().sum(), M.p_anio_previo.isna().sum())
    log.info("departamentos: %d | semanas: %d", M.dep.nunique(), M.t_origen.nunique())
