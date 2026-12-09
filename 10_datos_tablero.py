"""Etapa 10. Prepara los datos del tablero web (tablero/data.json) a partir de las salidas de las etapas 3 a 8.

Geometría: Marco Geoestadístico Nacional 2018 del DANE (departamentos), tomada del repositorio público
caticoa3/colombia_mapa en GitHub; se proyecta a coordenadas planas (equirectangular con corrección por latitud).
Solo contiene datos agregados por departamento y semana; ningún dato de personas ni de prestadores.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from config import SALIDAS, PARQUET, DEPARTAMENTOS
from utiles import calendario

GEO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/claude/geo/936612.json")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/claude/tablero/data.json")
r2 = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 2)

serie = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
nat = pd.read_csv(SALIDAS / "serie_nacional_semanal.csv").sort_values(["año_f", "semana"])
cal = calendario(serie)
deps = sorted(DEPARTAMENTOS)
s = serie.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"])
P = s.pivot(index="t", columns="dep", values="p")[deps]
I = s.pivot(index="t", columns="dep", values="ira")[deps]
T = s.pivot(index="t", columns="dep", values="tot")[deps]
T0 = int(cal[cal.año_f == 2023].t.min()); TA = int(cal[cal.año_f == 2024].t.min()); TN = int(cal.t.max())

pred = pd.read_parquet(PARQUET / "predicciones_validacion.parquet")
PR = {}
for (cfg, mod, h), g in pred.groupby(["config", "modelo", "horizonte"]):
    piv = g.pivot_table(index="t_objetivo", columns="dep", values="y_pred").reindex(range(T0, TN + 1))
    PR.setdefault(cfg, {}).setdefault(mod, {})[str(h)] = {d: [r2(v) for v in piv[d]] if d in piv else [] for d in deps}

al = pd.read_parquet(PARQUET / "alertas.parquet")
AL = {}
for (cfg, met), g in al.groupby(["config", "metodo"]):
    piv = g.pivot_table(index="t", columns="dep", values="alerta").reindex(range(TA, TN + 1))
    AL.setdefault(cfg, {})[met] = {d: "".join("-" if pd.isna(v) else str(int(v)) for v in piv[d]) for d in deps}

met = pd.read_csv(SALIDAS / "metricas_validacion.csv")
mej = pd.read_csv(SALIDAS / "mejora_vs_referencia.csv")
imp = pd.read_csv(SALIDAS / "importancia_variables.csv")
conc = pd.read_csv(SALIDAS / "concordancia_alertas.csv")
sens = pd.read_csv(SALIDAS / "sensibilidad_umbral_residuo.csv")

# geometría
g = json.load(open(GEO, encoding="utf8"))
lat0 = math.radians(4.5)
def proj(lon, lat): return (lon * math.cos(lat0), -lat)
codigo = {v[0]: k for k, v in DEPARTAMENTOS.items()}
shapes = {}
for f in g["features"]:
    k = codigo[f["properties"]["DPTO_CCDGO"]]
    geom = f["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    shapes[k] = [[[round(c, 3) for c in proj(*pt)] for pt in ring] for poly in polys for ring in poly[:1]]
assert set(shapes) == set(deps)

data = {
    "deps": [{"k": d, "cod": DEPARTAMENTOS[d][0], "nom": DEPARTAMENTOS[d][1]} for d in deps],
    "sem": [{"a": int(a), "s": int(w), "ini": str(i.date())} for a, w, i in zip(cal.año_f, cal.semana, cal.inicio)],
    "T0": T0, "TA": TA,
    "p": {d: [r2(v) for v in P[d]] for d in deps},
    "ira": {d: [int(v) for v in I[d]] for d in deps},
    "tot": {d: [int(v) for v in T[d]] for d in deps},
    "pnat": [r2(v) for v in nat.p], "tnat": [int(v) for v in nat.tot], "inat": [int(v) for v in nat.ira],
    "pred": PR, "alert": AL,
    "met": met.round(3).to_dict("records"), "mej": mej.round(2).to_dict("records"),
    "imp": imp.round(3).to_dict("records"), "conc": conc.round(2).to_dict("records"), "sens": sens.to_dict("records"),
    "geo": shapes,
}
def limpiar(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)): return None
    if isinstance(o, dict): return {k: limpiar(v) for k, v in o.items()}
    if isinstance(o, list): return [limpiar(v) for v in o]
    return o
data = limpiar(data)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf8")
print(OUT, round(OUT.stat().st_size / 1e6, 2), "MB")
