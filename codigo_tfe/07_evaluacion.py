"""Etapa 7. Métricas de la validación (MAE, RMSE, MASE), criterio de mejora e importancia de variables.

Entrada : SALIDAS/parquet/predicciones_validacion.parquet, matriz_variables.parquet
Salida  : SALIDAS/parquet/metricas_validacion.parquet y SALIDAS/metricas_validacion.csv
          SALIDAS/parquet/importancia_variables.parquet
Definiciones:
  MAE y RMSE: en puntos porcentuales de la proporción, agrupando todas las filas departamento-semana.
  MASE: MAE del departamento dividido por el MAE del ingenuo estacional (rezago de 52 semanas) en el
        periodo de entrenamiento de esa configuración hasta el inicio del bloque; se promedia entre
        departamentos con el mismo peso.
  Mejora a 1 semana (cuando SARIMA no es estimable solo se compara con el ingenuo estacional; ver
        la columna referencias_disponibles): (MAE de la mejor referencia - MAE del mejor modelo de ML) / MAE de la mejor referencia.
  Criterio de éxito (provisional, fijado antes de ver resultados): mejora >= 10 % a 1 semana.
Aviso: los tres bloques se usan para comparar y elegir; no hay un conjunto de prueba independiente. Las
cifras describen la validación y no deben leerse como el desempeño esperado en producción.
Importancia: aumento del MAE al permutar un grupo de variables (10 repeticiones) en el último reajuste
del bloque 2025, para el mejor modelo de ML de cada configuración y horizonte.
"""
import numpy as np
import pandas as pd
from importlib import import_module
from config import SALIDAS, PARQUET, HORIZONTES, PRIMER_ANIO_SIN_COVID, SEMILLA, REAJUSTE_CADA, DEPARTAMENTOS
from utiles import calendario, registro

log = registro("07_evaluacion")
V = import_module("06_validacion")
REFERENCIAS = ["ingenuo_estacional", "sarima"]
ML = ["random_forest", "gradient_boosting"]


def escalas_mase(serie, cal):
    P = serie.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"]).pivot(index="t", columns="dep", values="p")
    ini = cal.groupby("año_f").t.min().to_dict()
    out = {}
    for cfg, anio0 in V.CONFIGS.items():
        for b in V.BLOQUES_PRUEBA:
            t_ini, t_fin = ini[anio0], ini[b] - 1
            d = (P - P.shift(52)).abs().loc[max(t_ini, 52):t_fin]
            out[(cfg, b)] = d.mean()
    return out


def metricas(pred, esc):
    filas = []
    for (cfg, b, h, mod), g in pred.groupby(["config", "bloque", "horizonte", "modelo"]):
        g = g.dropna(subset=["y_pred"])
        if g.empty:
            filas.append(dict(config=cfg, bloque=b, horizonte=h, modelo=mod, n=0)); continue
        e = (g.y_pred - g.y_real)
        mae_dep = e.abs().groupby(g.dep).mean()
        filas.append(dict(config=cfg, bloque=b, horizonte=h, modelo=mod, n=len(g), departamentos=g.dep.nunique(),
                          mae=e.abs().mean(), rmse=float(np.sqrt((e ** 2).mean())),
                          mase=float((mae_dep / esc[(cfg, b)].loc[mae_dep.index]).mean())))
    return pd.DataFrame(filas)


def metricas_agrupadas(pred, esc):
    """Bloques juntos, con las MISMAS filas para todos los modelos (donde SARIMA no es estimable se descartan esas filas)."""
    filas = []
    for (cfg, h), g in pred.groupby(["config", "horizonte"]):
        # filas comunes: solo las filas (departamento, origen) donde TODOS los modelos tienen predicción
        ok = g.groupby(["dep", "t_origen"]).y_pred.transform(lambda x: x.notna().all())
        g = g[ok]
        for mod, gm in g.groupby("modelo"):
            gm = gm.dropna(subset=["y_pred"])
            if gm.empty:
                continue
            e = gm.y_pred - gm.y_real
            # MASE agrupado: media de los MASE de cada bloque ponderada por filas
            m = []
            for b, gb in gm.groupby("bloque"):
                mae_dep = (gb.y_pred - gb.y_real).abs().groupby(gb.dep).mean()
                m.append((len(gb), (mae_dep / esc[(cfg, b)].loc[mae_dep.index]).mean()))
            filas.append(dict(config=cfg, bloque="agrupado", horizonte=h, modelo=mod, n=len(gm),
                              departamentos=gm.dep.nunique(), mae=e.abs().mean(), rmse=float(np.sqrt((e ** 2).mean())),
                              mase=float(np.average([x[1] for x in m], weights=[x[0] for x in m]))))
    return pd.DataFrame(filas)


def mejora(met):
    filas = []
    for (cfg, b, h), g in met.groupby(["config", "bloque", "horizonte"]):
        g = g[g.n > 0]
        ref, ml = g[g.modelo.isin(REFERENCIAS)], g[g.modelo.isin(ML)]
        if ref.empty or ml.empty:
            continue
        r, m = ref.loc[ref.mae.idxmin()], ml.loc[ml.mae.idxmin()]
        filas.append(dict(config=cfg, bloque=b, horizonte=h, referencias_disponibles="+".join(sorted(ref.modelo)),
                          mejor_referencia=r.modelo, mae_referencia=r.mae,
                          mejor_ml=m.modelo, mae_ml=m.mae, mejora_pct=100 * (r.mae - m.mae) / r.mae,
                          cumple_criterio_10pct=bool(100 * (r.mae - m.mae) / r.mae >= 10)))
    return pd.DataFrame(filas)


def importancia(pred, met_agr, M, deps):
    filas = []
    rng = np.random.default_rng(SEMILLA)
    ult = M[(M.año_origen == V.BLOQUES_PRUEBA[-1]) & M.y.notna()]          # origenes con objetivo observado
    t0 = M[M.año_origen == V.BLOQUES_PRUEBA[-1]].t_origen.min()
    tc = t0 + ((ult.t_origen.max() - t0) // REAJUSTE_CADA) * REAJUSTE_CADA
    for cfg, anio0 in V.CONFIGS.items():
        for h in HORIZONTES:
            g = met_agr[(met_agr.config == cfg) & (met_agr.horizonte == h) & met_agr.modelo.isin(ML)]
            mod = g.loc[g.mae.idxmin(), "modelo"]
            mh = M[(M.horizonte == h) & M.y.notna()]
            tr = mh[(mh.t_objetivo <= tc) & (mh.año_objetivo >= anio0)]
            te = mh[mh.t_origen >= tc]
            m = V.ajustar_ml(mod, tr, deps)
            X = V.matriz_rf(te, deps) if mod == "random_forest" else V.matriz_hgb(te)
            base = np.abs(m.predict(X) - te.y.values).mean()
            for gr, cols in V.grupos_variables(X.columns).items():
                aum = []
                for _ in range(10):
                    Xp = X.copy()
                    idx = rng.permutation(len(Xp))
                    Xp[cols] = X[cols].to_numpy()[idx]
                    aum.append(np.abs(m.predict(Xp) - te.y.values).mean() - base)
                filas.append(dict(config=cfg, horizonte=h, modelo=mod, grupo=gr, aumento_mae=float(np.mean(aum)),
                                  mae_base=float(base), n_prueba=len(te)))
    return pd.DataFrame(filas)


if __name__ == "__main__":
    pred = pd.read_parquet(PARQUET / "predicciones_validacion.parquet")
    serie = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
    cal = calendario(serie)
    esc = escalas_mase(serie, cal)
    met = pd.concat([metricas(pred, esc), metricas_agrupadas(pred, esc)], ignore_index=True)
    met["bloque"] = met.bloque.astype(str)
    mej = mejora(met)
    met.to_parquet(PARQUET / "metricas_validacion.parquet", index=False)
    mej.to_parquet(PARQUET / "mejora_vs_referencia.parquet", index=False)
    met.round(4).to_csv(SALIDAS / "metricas_validacion.csv", index=False)
    mej.round(4).to_csv(SALIDAS / "mejora_vs_referencia.csv", index=False)
    M = pd.read_parquet(PARQUET / "matriz_variables.parquet")
    deps = sorted(M.dep.unique())
    imp = importancia(pred, met[met.bloque == "agrupado"], M, deps)
    imp.to_parquet(PARQUET / "importancia_variables.parquet", index=False)
    imp.round(4).to_csv(SALIDAS / "importancia_variables.csv", index=False)
    log.info("métricas: %d filas | mejora: %d filas", len(met), len(mej))
