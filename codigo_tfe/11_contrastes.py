"""Etapa 11. Contrastes adicionales sobre la validación (Capítulo 6).

Calcula, solo con las predicciones ya generadas en la etapa 6:
  - MAE de la persistencia (repetir el último valor observado en el origen) como referencia adicional;
  - contraste tipo Diebold-Mariano entre Random Forest y SARIMA (diferencia de error absoluto promediada
    por semana, varianza de Newey-West con rezagos = horizonte - 1... se usa h);
  - MAE por departamento sobre las filas comunes a los cuatro modelos y número de departamentos
    en que cada modelo obtiene el menor MAE;
  - comparación de las dos configuraciones sobre los mismos bloques (2024 y 2025).
Salida: SALIDAS/contrastes_modelos.csv, SALIDAS/mae_departamento.csv, SALIDAS/persistencia.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from config import SALIDAS, PARQUET
from utiles import registro

def main():
    log = registro("11_contrastes")
    P = PARQUET / "actual"
    pred = pd.read_parquet(P / "hecho_prediccion.parquet")
    serie = pd.read_parquet(P / "hecho_serie.parquet")[["cod_dep", "t", "proporcion_ira"]]
    dep = pd.read_parquet(P / "dim_departamento.parquet")
    pred["ae"] = (pred.proporcion_real - pred.proporcion_predicha).abs()
    # persistencia: valor observado en el origen
    o = serie.rename(columns={"t": "t_origen", "proporcion_ira": "persistencia"})
    base = pred[pred.modelo == "random_forest"].merge(o, on=["cod_dep", "t_origen"], how="left")
    base["ae_pers"] = (base.proporcion_real - base.persistencia).abs()
    filas = []
    for cfg in ["con_2020_2021", "sin_2020_2021"]:
        for h in (1, 2, 4):
            q = pred[(pred.config == cfg) & (pred.horizonte == h)]
            w = q.pivot_table(index=["cod_dep", "t"], columns="modelo", values="ae").dropna()
            b = base[(base.config == cfg) & (base.horizonte == h)].set_index(["cod_dep", "t"]).loc[w.index]
            w["persistencia"] = b.ae_pers.values
            mae = w.mean()
            for ref in ("sarima", "persistencia"):
                d = (w.random_forest - w[ref]).groupby(level="t").mean()
                n = len(d); g = d - d.mean(); var = (g @ g) / n
                for k in range(1, h + 1):
                    var += 2 * (1 - k / (h + 1)) * (g.values[k:] @ g.values[:-k]) / n
                dm = d.mean() / np.sqrt(var / n); pv = 2 * (1 - stats.t.cdf(abs(dm), n - 1))
                filas.append(dict(config=cfg, horizonte=h, referencia=ref, filas_comunes=len(w), semanas=n,
                                  mae_rf=round(mae.random_forest, 4), mae_referencia=round(mae[ref], 4),
                                  mejora_pct=round(100 * (1 - mae.random_forest / mae[ref]), 2),
                                  dif_media=round(d.mean(), 4), estadistico_dm=round(dm, 2), p_valor=round(pv, 4)))
    pd.DataFrame(filas).to_csv(SALIDAS / "contrastes_modelos.csv", index=False)
    # por departamento
    nm = dict(zip(dep.cod_dep, dep.departamento)); out = []
    for cfg in ["con_2020_2021", "sin_2020_2021"]:
        for h in (1, 2, 4):
            q = pred[(pred.config == cfg) & (pred.horizonte == h)]
            w = q.pivot_table(index=["cod_dep", "t"], columns="modelo", values="ae").dropna()
            m = w.groupby(level=0).mean(); m["mejor"] = m.idxmin(axis=1)
            for cod, r in m.iterrows():
                out.append(dict(config=cfg, horizonte=h, cod_dep=cod, departamento=nm[cod],
                                **{k: round(r[k], 4) for k in m.columns if k != "mejor"}, mejor=r["mejor"]))
    pd.DataFrame(out).to_csv(SALIDAS / "mae_departamento.csv", index=False)
    # persistencia agrupada y comparación de configuraciones en los mismos bloques
    pe = []
    for cfg in ["con_2020_2021", "sin_2020_2021"]:
        for bl in ("2023", "2024", "2025", "2024-2025"):
            for h in (1, 2, 4):
                b = base[(base.config == cfg) & (base.horizonte == h)]
                b = b[b.bloque_prueba.astype(str).isin(bl.split("-") if "-" in bl else [bl]) | (bl == "2024-2025") & b.bloque_prueba.isin([2024, 2025])]
                if len(b):
                    q = pred[(pred.config == cfg) & (pred.horizonte == h) & (pred.bloque_prueba.isin(b.bloque_prueba.unique()))]
                    mm = q.groupby("modelo").ae.mean().round(4).to_dict()
                    pe.append(dict(config=cfg, bloque=bl, horizonte=h, n=len(b), mae_persistencia=round(b.ae_pers.mean(), 4), **mm))
    pd.DataFrame(pe).drop_duplicates().to_csv(SALIDAS / "persistencia.csv", index=False)
    log.info("contrastes escritos")

if __name__ == "__main__":
    main()
