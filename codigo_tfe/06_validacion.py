"""Etapa 6. Validación de origen móvil: referencias (ingenuo estacional, SARIMA) y modelos (RF, GB).

Entrada : SALIDAS/parquet/matriz_variables.parquet, SALIDAS/serie_departamento_semanal.csv
Salida  : SALIDAS/parquet/predicciones_validacion.parquet
Diseño (Tabla 21 del documento, con la implementación que se declara aquí):
  * Dos configuraciones de entrenamiento: 'con_2020_2021' (objetivos desde 2020) y 'sin_2020_2021'
    (objetivos desde 2022). En la segunda, 2020-2021 NO entra como objetivo de entrenamiento, pero puede
    aparecer como historia en los rezagos (p. ej. el rezago anual de 2022). Excluirlo también como historia
    haría imposible el rezago anual en 2022 y 2023 (decisión metodológica a ratificar).
  * Bloques de prueba 2023, 2024 y 2025. Dentro de cada bloque se reentrena cada REAJUSTE_CADA semanas con
    ventana expansiva: en el origen Tc solo se usan filas cuyo objetivo ya estaba observado (t_objetivo <= Tc).
  * Un modelo global (todos los departamentos) por horizonte. RF: departamento en variables indicadoras.
    GB: HistGradientBoostingRegressor con el departamento como variable categórica.
  * SARIMA(1,0,0)(1,0,0)_52 con constante, uno por departamento, ajustado en la ventana de entrenamiento
    y actualizado con los datos observados sin reestimar entre reajustes. Se omite si hay < MIN_OBS_SARIMA datos.
  * Hiperparámetros fijos (config.py): no se ajustaron con los datos de prueba.
"""
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from config import (SALIDAS, PARQUET, HORIZONTES, BLOQUES_PRUEBA, PRIMER_ANIO_SIN_COVID, REAJUSTE_CADA,
                    MODELOS_RF, MODELOS_HGB, SARIMA_ORDEN, SARIMA_ESTACIONAL, MIN_OBS_SARIMA, SEMILLA)
from utiles import calendario, registro

log = registro("06_validacion")
warnings.filterwarnings("ignore")
CONFIGS = {"con_2020_2021": 2020, "sin_2020_2021": PRIMER_ANIO_SIN_COVID}
NUM = ["p_t", "p_t1", "p_t2", "p_t3", "media2", "media4", "p_anio_previo", "sen_sem", "cos_sem", "fin_anio", "semana_santa"]


def grupos_variables(columnas):
    """Grupos usados también para la importancia agrupada (etapa 7)."""
    return {"Rezagos recientes": ["p_t", "p_t1", "p_t2", "p_t3"], "Medias móviles": ["media2", "media4"],
            "Mismo periodo del año anterior": ["p_anio_previo"], "Semana epidemiológica (cíclica)": ["sen_sem", "cos_sem"],
            "Calendario (fin de año, Semana Santa)": ["fin_anio", "semana_santa"],
            "Departamento": [c for c in columnas if c.startswith("dep_") or c == "cod_dep"]}


def matriz_rf(d, deps):
    X = d[NUM].copy()
    for k, dep in enumerate(deps):
        X[f"dep_{k}"] = (d.cod_dep.values == k).astype(np.int8)
    return X


def matriz_hgb(d):
    return d[NUM + ["cod_dep"]]


def ajustar_ml(nombre, tr, deps):
    if nombre == "random_forest":
        m = RandomForestRegressor(random_state=SEMILLA, **MODELOS_RF)
        m.fit(matriz_rf(tr, deps), tr.y)
    else:
        m = HistGradientBoostingRegressor(random_state=SEMILLA, categorical_features=[len(NUM)], **MODELOS_HGB)
        m.fit(matriz_hgb(tr), tr.y)
    return m


def predecir_ml(nombre, m, te, deps):
    return m.predict(matriz_rf(te, deps) if nombre == "random_forest" else matriz_hgb(te))


def sarima_dep(dep, y, ini, tc, origenes):
    """Ajusta con y[ini..tc] y pronostica 4 semanas desde cada origen; devuelve {t_origen: [h1..h4]}."""
    if tc - ini + 1 < MIN_OBS_SARIMA:
        return dep, {}
    try:
        res = SARIMAX(y[ini:tc + 1], order=SARIMA_ORDEN, seasonal_order=SARIMA_ESTACIONAL, trend="c",
                      enforce_stationarity=False).fit(disp=False, maxiter=100)
    except Exception as e:                                           # no convergencia: se registra y se omite
        return dep, {"error": str(e)[:80]}
    sal = {}
    for t in origenes:
        try:
            sal[t] = res.apply(y[ini:t + 1]).forecast(max(HORIZONTES))
        except Exception:
            sal[t] = np.full(max(HORIZONTES), np.nan)
    return dep, sal


def main():
    M = pd.read_parquet(PARQUET / "matriz_variables.parquet")
    serie = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
    cal = calendario(serie)
    deps = sorted(M.dep.unique())
    P = serie.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"]).pivot(index="t", columns="dep", values="p")[deps]
    ini_anio = cal.groupby("año_f").t.min().to_dict()
    n_sem = cal.groupby("año_f").semana.max().to_dict()
    sal = []
    for cfg, anio0 in CONFIGS.items():
        for bloque in BLOQUES_PRUEBA:
            t0 = ini_anio[bloque]
            inicios = list(range(t0, t0 + n_sem[bloque], REAJUSTE_CADA))
            for k, tc in enumerate(inicios):
                fin_chunk = (inicios[k + 1] if k + 1 < len(inicios) else t0 + n_sem[bloque])
                origenes = [t for t in range(tc, fin_chunk) if t < P.index.max()]   # el último origen no tiene objetivo observado
                if not origenes:
                    continue
                # SARIMA (todos los horizontes a la vez)
                ini_s = 0 if anio0 == 2020 else ini_anio[PRIMER_ANIO_SIN_COVID]
                res = Parallel(n_jobs=2)(delayed(sarima_dep)(dp, P[dp].to_numpy(), ini_s, tc, origenes) for dp in deps)
                sar = dict(res)
                fallos = [d for d, v in sar.items() if "error" in v]
                if fallos:
                    log.warning("SARIMA sin convergencia %s %s %s: %s", cfg, bloque, tc, fallos)
                for h in HORIZONTES:
                    mh = M[(M.horizonte == h) & M.y.notna()]
                    tr = mh[(mh.t_objetivo <= tc) & (mh.año_objetivo >= anio0)]
                    te = mh[mh.t_origen.isin(origenes)]
                    base = te[["dep", "cod_dep", "t_origen", "t_objetivo", "año_objetivo", "semana_objetivo", "y"]].rename(columns={"y": "y_real"})
                    base = base.assign(config=cfg, bloque=bloque, horizonte=h, tc=tc, n_entrenamiento=len(tr))
                    # referencia ingenua estacional: valor de la misma semana un año antes (t+h-52)
                    sal.append(base.assign(modelo="ingenuo_estacional", y_pred=te.p_anio_previo.values))
                    # SARIMA
                    ys = []
                    for dp, t in zip(te.dep.values, te.t_origen.values):
                        f = sar[dp].get(t) if sar[dp] and "error" not in sar[dp] else None
                        ys.append(np.nan if f is None else f[h - 1])
                    sal.append(base.assign(modelo="sarima", y_pred=ys))
                    for nombre in ("random_forest", "gradient_boosting"):
                        m = ajustar_ml(nombre, tr, deps)
                        sal.append(base.assign(modelo=nombre, y_pred=predecir_ml(nombre, m, te, deps)))
                    log.info("%s | bloque %d | reajuste en t=%d | h=%d | entrenamiento=%d | prueba=%d",
                             cfg, bloque, tc, h, len(tr), len(te))
    out = pd.concat(sal, ignore_index=True)
    out.to_parquet(PARQUET / "predicciones_validacion.parquet", index=False)
    log.info("predicciones guardadas: %d filas | SARIMA con NaN: %d", len(out), int(out[out.modelo == "sarima"].y_pred.isna().sum()))


if __name__ == "__main__":
    main()
