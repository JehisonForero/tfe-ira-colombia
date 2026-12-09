"""Etapa 8. Detección de anomalías y comparación con el canal endémico y EARS/CUSUM.

Entrada : predicciones_validacion.parquet, metricas_validacion.parquet, serie_departamento_semanal.csv
Salida  : SALIDAS/parquet/alertas.parquet, SALIDAS/parquet/concordancia_alertas.parquet (y CSV)
Métodos (todos evalúan la semana observada t con información hasta t; solo se alerta por exceso):
  residuo_modelo : residuo = observado - predicho a 1 semana por el modelo de ML de menor MAE en 2023-2025.
                   Se estandariza por departamento con 1,4826*MAD de los residuos de calibración. El umbral es el
                   cuantil Q_UMBRAL_RESIDUO de los residuos estandarizados de calibración. Calibración: bloque 2023
                   para alertar en 2024; bloques 2023-2024 para 2025 (2023 solo calibra, no genera alertas).
  canal_endemico : límite superior = percentil CANAL_PERCENTIL de las semanas w-1, w, w+1 de los años de referencia
                   anteriores al bloque (según la configuración: desde 2020 o desde 2022).
  ears_c1, ears_c2 : (x_t - media de la base) / desviación de la base > EARS_K; base de EARS_BASE semanas
                   (C1: t-8..t-1; C2: t-10..t-3, con banda de guarda de EARS_GUARDA semanas).
  cusum          : S_t = max(0, S_{t-1} + z_t - CUSUM_K) con z de C2; alerta si S_t > CUSUM_H y S se reinicia.
Todos los parámetros son provisionales (config.py). La verificación de plausibilidad con IRAG Inusitado
(evento 348) no se ejecuta aquí porque los archivos de ese evento aún no están en la carpeta de datos.
Las alertas no se evalúan contra una verdad de referencia: solo se mide su concordancia entre métodos.
"""
import numpy as np
import pandas as pd
from itertools import combinations
from config import (SALIDAS, PARQUET, Q_UMBRAL_RESIDUO, CANAL_PERCENTIL, EARS_BASE, EARS_GUARDA, EARS_K,
                    CUSUM_K, CUSUM_H, PRIMER_ANIO_SIN_COVID, DATOS)
from utiles import calendario, registro

log = registro("08_anomalias")
ML = ["random_forest", "gradient_boosting"]
EVALUAR = (2024, 2025)
SD_MIN = 0.1                                   # puntos porcentuales: evita z gigantes con desviación casi nula


def ears_cusum(P, cal):
    filas = []
    for dep in P.columns:
        x = P[dep].to_numpy(); n = len(x); s = 0.0
        for t in range(EARS_BASE + EARS_GUARDA, n):
            z = {}
            for nombre, g in (("ears_c1", 0), ("ears_c2", EARS_GUARDA)):
                base = x[t - g - EARS_BASE:t - g]
                z[nombre] = (x[t] - base.mean()) / max(base.std(ddof=1), SD_MIN)
                filas.append((nombre, dep, t, x[t], z[nombre], int(z[nombre] > EARS_K)))
            s = max(0.0, s + z["ears_c2"] - CUSUM_K)
            alerta = s > CUSUM_H
            filas.append(("cusum", dep, t, x[t], s, int(alerta)))
            if alerta:
                s = 0.0
    return pd.DataFrame(filas, columns=["metodo", "dep", "t", "observado", "estadistico", "alerta"])


def canal(P, cal, anio0):
    ini = cal.groupby("año_f").t.min().to_dict(); nsem = cal.groupby("año_f").semana.max().to_dict()
    sem = cal.set_index("t")
    filas = []
    for b in EVALUAR:
        refs = [a for a in range(anio0, b)]
        for dep in P.columns:
            for t in range(ini[b], ini[b] + nsem[b]):
                w = int(sem.loc[t, "semana"])
                vals = []
                for a in refs:
                    for ww in (w - 1, w, w + 1):
                        if 1 <= ww <= nsem[a]:
                            vals.append(P.loc[ini[a] + ww - 1, dep])
                lim = np.percentile(vals, CANAL_PERCENTIL)
                filas.append(("canal_endemico", dep, t, P.loc[t, dep], lim, int(P.loc[t, dep] > lim)))
    return pd.DataFrame(filas, columns=["metodo", "dep", "t", "observado", "estadistico", "alerta"])


def residuos(pred, modelo, cal, q):
    g = pred[(pred.modelo == modelo) & (pred.horizonte == 1)].copy()
    g["t"] = g.t_objetivo
    g["res"] = g.y_real - g.y_pred
    filas = []
    for b in EVALUAR:
        calib = g[g.bloque < b]
        esc = 1.4826 * (calib.res - calib.groupby("dep").res.transform("median")).abs().groupby(calib.dep).median()
        esc = esc.clip(lower=SD_MIN / 2)
        z_cal = (calib.res / calib.dep.map(esc))
        umbral = float(z_cal.quantile(q))
        ev = g[g.bloque == b]
        z = ev.res / ev.dep.map(esc)
        filas.append(pd.DataFrame({"metodo": f"residuo_modelo", "dep": ev.dep.values, "t": ev.t.values,
                                   "observado": ev.y_real.values, "estadistico": z.values,
                                   "alerta": (z > umbral).astype(int).values, "umbral": umbral}))
    return pd.concat(filas)


def episodios(df):
    """Episodios = semanas consecutivas con alerta en un departamento."""
    out = []
    for dep, g in df[df.alerta == 1].groupby("dep"):
        ts = np.sort(g.t.unique())
        ini = ts[0]; prev = ts[0]
        for t in ts[1:]:
            if t != prev + 1:
                out.append((dep, ini, prev)); ini = t
            prev = t
        out.append((dep, ini, prev))
    return pd.DataFrame(out, columns=["dep", "inicio", "fin"])


def concordancia(al, cal, cfg):
    t_eval = cal[cal.año_f.isin(EVALUAR)].t
    al = al[al.t.isin(t_eval)]
    wide = al.pivot_table(index=["dep", "t"], columns="metodo", values="alerta", aggfunc="max")
    filas = []
    for a, b in combinations(wide.columns, 2):
        w = wide[[a, b]].dropna()                         # solo dep-semanas donde ambos métodos evalúan
        x, y = w[a], w[b]
        po = (x == y).mean(); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
        ea, eb = episodios(al[al.metodo == a]), episodios(al[al.metodo == b])
        sol, dif = 0, []
        for _, e in ea.iterrows():
            m = eb[(eb.dep == e.dep) & (eb.inicio <= e.fin + 1) & (eb.fin >= e.inicio - 1)]
            if len(m):
                sol += 1; dif.append(e.inicio - m.inicio.min())
        filas.append(dict(config=cfg, metodo_a=a, metodo_b=b, alertas_a=int(x.sum()), alertas_b=int(y.sum()),
                          dep_semanas=len(w), kappa=kappa, episodios_a=len(ea), episodios_b=len(eb),
                          episodios_a_con_b=sol, prop_a_con_b=sol / len(ea) if len(ea) else np.nan,
                          mediana_adelanto_a_vs_b=float(np.median(dif)) if dif else np.nan))
    return pd.DataFrame(filas)


if __name__ == "__main__":
    pred = pd.read_parquet(PARQUET / "predicciones_validacion.parquet")
    met = pd.read_parquet(PARQUET / "metricas_validacion.parquet")
    serie = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
    cal = calendario(serie)
    P = serie.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"]).pivot(index="t", columns="dep", values="p")
    base = ears_cusum(P, cal)
    todos, conc, sens = [], [], []
    for cfg, anio0 in (("con_2020_2021", 2020), ("sin_2020_2021", PRIMER_ANIO_SIN_COVID)):
        m = met[(met.config == cfg) & (met.horizonte == 1) & (met.bloque == "agrupado") & met.modelo.isin(ML)]
        modelo = m.loc[m.mae.idxmin(), "modelo"]
        log.info("%s: modelo para el residuo = %s", cfg, modelo)
        r = residuos(pred[pred.config == cfg], modelo, cal, Q_UMBRAL_RESIDUO)
        al = pd.concat([r, base, canal(P, cal, anio0)], ignore_index=True)
        al = al[al.t.isin(cal[cal.año_f.isin(EVALUAR)].t)]
        al = al.merge(cal[["t", "año_f", "semana", "inicio"]], on="t").assign(config=cfg, modelo_residuo=modelo)
        todos.append(al); conc.append(concordancia(al, cal, cfg))
        for q in (0.95, 0.975, 0.99):
            rq = residuos(pred[pred.config == cfg], modelo, cal, q)
            sens.append(dict(config=cfg, cuantil=q, alertas=int(rq.alerta.sum()), dep_semanas=len(rq),
                             tasa=float(rq.alerta.mean())))
        log.info("%s | alertas por método: %s", cfg, al.groupby("metodo").alerta.sum().to_dict())
    al = pd.concat(todos, ignore_index=True)
    al.to_parquet(PARQUET / "alertas.parquet", index=False)
    cc = pd.concat(conc, ignore_index=True)
    cc.to_parquet(PARQUET / "concordancia_alertas.parquet", index=False)
    cc.round(3).to_csv(SALIDAS / "concordancia_alertas.csv", index=False)
    pd.DataFrame(sens).round(4).to_csv(SALIDAS / "sensibilidad_umbral_residuo.csv", index=False)
    if not list(DATOS.glob("*348*")):
        log.warning("Sin archivos del evento 348 en %s: la verificación de plausibilidad queda pendiente", DATOS)
