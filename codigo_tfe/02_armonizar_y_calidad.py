"""Etapa 2. Control de calidad por año y armonización territorial.

Entrada : CACHE/dAAAA.pkl
Salida  : SALIDAS/calidad_por_anio.json      indicadores de calidad por año (Tabla 19 del documento)
          CACHE/all_harm.pkl                 filas con departamento armonizado y motivo de exclusión
Reglas de exclusión (provisionales, se ratifican en el análisis exploratorio):
  sin_departamento      no se pudo asignar departamento ni por nombre ni por cod_mun
  semana53_en_2021      filas con semana 53 en 2021 (el año epidemiológico 2021 tiene 52 semanas)
  total_cero            tot_exturg == 0 (la proporción no está definida)
  ira_mayor_total       tot_iraext > tot_exturg (inconsistente)
Los distritos (Barranquilla, Cartagena, Santa Marta, Buenaventura, Cali) se asignan a su
departamento. Los departamentos nulos se recuperan por cod_mun con una tabla aprendida de 2020-2021.
"""
import json
import pandas as pd
from config import CACHE, SALIDAS, ANIOS, COLUMNAS_PII, DISTRITOS, COD_DEP_DISTRITO

EDADES_IRA = [f"iracext_{i}" for i in range(1, 8)]
EDADES_TOT = [f"totcext_{i}" for i in range(1, 8)]
NUM = ["semana", "año", "tot_iraext", "tot_exturg", "ajuste"] + EDADES_IRA + EDADES_TOT
CLAVE = ["cod_pre", "cod_sub", "semana"]


def calidad_anual(anio: int):
    d = pd.read_pickle(CACHE / f"d{anio}.pkl")
    pii = [c for c in COLUMNAS_PII if c in d.columns]
    d = d.drop(columns=pii)                                # PII fuera desde la ingesta
    for c in NUM:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    r = {"pii_cols_descartadas": pii, "filas": len(d), "columnas": d.shape[1],
         "anios_en_col_año": sorted(d["año"].dropna().unique().astype(int).tolist()),
         "semana_min": int(d.semana.min()), "semana_max": int(d.semana.max()),
         "n_semanas": int(d.semana.nunique()), "departamentos": int(d.ndep_notif.nunique()),
         "sedes": int(d[["cod_pre", "cod_sub"]].drop_duplicates().shape[0])}
    r["nulos_clave"] = {c: int(d[c].isna().sum()) for c in
                        ["semana", "tot_iraext", "tot_exturg", "ndep_notif", "cod_pre", "cod_sub"]}
    r["total_cero"] = int((d.tot_exturg == 0).sum())
    r["ira_mayor_total"] = int((d.tot_iraext > d.tot_exturg).sum())
    r["valores_negativos"] = int(((d.tot_iraext < 0) | (d.tot_exturg < 0)).sum())
    dup = d.duplicated(CLAVE, keep=False)
    g = d[dup].groupby(CLAVE)
    r["duplicados_filas"] = int(dup.sum())
    r["duplicados_claves"] = int(d[dup].drop_duplicates(CLAVE).shape[0])
    r["duplicados_con_ira_distinta"] = int((g.tot_iraext.nunique() > 1).sum())
    r["duplicados_con_total_distinto"] = int((g.tot_exturg.nunique() > 1).sum())
    r["suma_por_edad_coincide_ira"] = float((d[EDADES_IRA].sum(axis=1) == d.tot_iraext).mean())
    r["suma_por_edad_coincide_total"] = float((d[EDADES_TOT].sum(axis=1) == d.tot_exturg).mean())
    r["ira_total_bruto"] = int(d.tot_iraext.sum())
    r["consultas_total_bruto"] = int(d.tot_exturg.sum())
    return r


def armonizar():
    ref = pd.concat([pd.read_pickle(CACHE / f"d{y}.pkl")[["cod_mun", "ndep_notif"]] for y in (2020, 2021)]).dropna()
    ref["dep"] = ref.ndep_notif.map(lambda s: DISTRITOS.get(s, s))
    ref["cod_mun"] = ref.cod_mun.astype(str)
    tabla_mun = ref.groupby("cod_mun").dep.agg(lambda x: x.mode().iat[0])

    filas, verif = [], []
    for y in ANIOS:
        d = pd.read_pickle(CACHE / f"d{y}.pkl")
        for c in ["semana", "tot_iraext", "tot_exturg"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d["cm"] = d.cod_mun.astype(str).str.zfill(5).str[:2]
        nulo = d.ndep_notif.isna()
        d["dep"] = d.ndep_notif.map(lambda s: DISTRITOS.get(s, s))
        if nulo.any():
            d.loc[nulo, "dep"] = d.loc[nulo, "cod_mun"].astype(str).map(tabla_mun).values
        for dist, cod in COD_DEP_DISTRITO.items():           # verificación del mapeo con DIVIPOLA
            s = d[d.ndep_notif == dist]
            if len(s):
                verif.append((y, dist, len(s), float((s.cm == cod).mean())))
        d["año_f"] = y
        d["excl"] = ""
        d.loc[d.dep.isna(), "excl"] = "sin_departamento"
        if y == 2021:
            d.loc[d.semana == 53, "excl"] = "semana53_en_2021"
        d.loc[(d.excl == "") & (d.tot_exturg == 0), "excl"] = "total_cero"
        d.loc[(d.excl == "") & (d.tot_iraext > d.tot_exturg), "excl"] = "ira_mayor_total"
        print(y, "exclusiones:", d.excl.value_counts().to_dict(), flush=True)
        filas.append(d[["año_f", "semana", "dep", "cod_pre", "cod_sub", "tot_iraext", "tot_exturg", "excl", "ajuste", "fec_aju"]])
    pd.concat(filas).to_pickle(CACHE / "all_harm.pkl")
    pd.DataFrame(verif, columns=["año", "distrito", "filas", "prop_cod_dep_ok"]).to_csv(
        SALIDAS / "verificacion_distritos_divipola.csv", index=False)


if __name__ == "__main__":
    res = {y: calidad_anual(y) for y in ANIOS}
    (SALIDAS / "calidad_por_anio.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
    armonizar()
