"""Etapa 3. Depuración final y series semanales (nacional y por departamento).

Entrada : CACHE/all_harm.pkl
Salida  : SALIDAS/serie_nacional_semanal.csv        año, semana, ira, tot, sedes, p
          SALIDAS/serie_departamento_semanal.csv    año, semana, dep, ira, tot, p
          SALIDAS/proporcion_departamento_anio.csv  dep, año, ira, tot, p  (Figura 3)
Regla de duplicados (provisional): para una misma clave (año, cod_pre, cod_sub, semana) se
conserva la fila con la fecha de ajuste (fec_aju) más reciente; ante empate, la última leída.
Variable objetivo: p = 100 * tot_iraext / tot_exturg (proporción de consultas por IRA), calculada
con las sumas del numerador y del denominador, no como promedio de proporciones de sedes.
"""
import pandas as pd
from config import CACHE, SALIDAS

a = pd.read_pickle(CACHE / "all_harm.pkl")
v = a[a.excl == ""].copy()
v["fa"] = pd.to_datetime(v.fec_aju, errors="coerce", dayfirst=True)
clave = ["año_f", "cod_pre", "cod_sub", "semana"]
antes = len(v)
v = v.sort_values("fa", na_position="first", kind="stable").drop_duplicates(clave, keep="last")
print("filas válidas:", antes, "| tras eliminar duplicados:", len(v), "| eliminadas:", antes - len(v))

nat = v.groupby(["año_f", "semana"]).agg(ira=("tot_iraext", "sum"), tot=("tot_exturg", "sum"),
                                         sedes=("cod_pre", "size")).reset_index()
nat["p"] = nat.ira / nat.tot * 100
dep = v.groupby(["año_f", "semana", "dep"]).agg(ira=("tot_iraext", "sum"), tot=("tot_exturg", "sum")).reset_index()
dep["p"] = dep.ira / dep.tot * 100
anual = v.groupby(["dep", "año_f"]).agg(ira=("tot_iraext", "sum"), tot=("tot_exturg", "sum")).reset_index()
anual["p"] = anual.ira / anual.tot * 100

nat.to_csv(SALIDAS / "serie_nacional_semanal.csv", index=False)
dep.to_csv(SALIDAS / "serie_departamento_semanal.csv", index=False)
anual.to_csv(SALIDAS / "proporcion_departamento_anio.csv", index=False)
print(nat.groupby("año_f").apply(lambda g: pd.Series({
    "semanas": g.semana.nunique(), "p_anual": round(g.ira.sum() / g.tot.sum() * 100, 2),
    "sedes_mediana": round(g.sedes.median())}), include_groups=False))
