"""Etapa 9. Exporta tablas en Parquet versionadas para Power BI (modelo en estrella) y un manifiesto.

Entrada : resultados de las etapas 3 a 8
Salida  : SALIDAS/parquet/versiones/AAAAMMDD_HHMMSS/*.parquet + manifiesto.json
          SALIDAS/parquet/actual/  (copia de la versión más reciente; es la carpeta que consume Power BI)
Tablas de dimensión: dim_departamento, dim_semana.  Tablas de hechos: hecho_serie, hecho_prediccion,
hecho_alerta, hecho_metrica, hecho_mejora, hecho_importancia, hecho_concordancia.
Relaciones sugeridas: hecho_*[cod_dep] -> dim_departamento[cod_dep]; hecho_*[t] -> dim_semana[t].
"""
import datetime as dt
import hashlib
import json
import shutil
import pandas as pd
from config import SALIDAS, PARQUET, DEPARTAMENTOS
import config
from utiles import calendario, registro

log = registro("09_exportar")


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    serie = pd.read_csv(SALIDAS / "serie_departamento_semanal.csv")
    cal = calendario(serie)
    dim_dep = pd.DataFrame([(v[0], v[1], k) for k, v in DEPARTAMENTOS.items()],
                           columns=["cod_dep", "departamento", "clave_origen"]).sort_values("cod_dep")
    cod = {k: v[0] for k, v in DEPARTAMENTOS.items()}
    dim_sem = cal.rename(columns={"año_f": "anio"})[["t", "anio", "semana", "inicio", "fin_anio", "semana_santa"]]
    dim_sem["fin"] = dim_sem.inicio + pd.Timedelta(days=6)
    dim_sem["periodo_covid_2020_2021"] = dim_sem.anio.isin([2020, 2021]).astype(int)
    s = serie.merge(cal[["año_f", "semana", "t"]], on=["año_f", "semana"])
    hecho_serie = s.assign(cod_dep=s.dep.map(cod)).rename(columns={"año_f": "anio", "ira": "consultas_ira",
                                                                     "tot": "consultas_totales", "p": "proporcion_ira"})
    hecho_serie = hecho_serie[["cod_dep", "t", "anio", "semana", "consultas_ira", "consultas_totales", "proporcion_ira"]]
    pred = pd.read_parquet(PARQUET / "predicciones_validacion.parquet")
    hecho_pred = pred.assign(cod_dep=pred.dep.map(cod)).rename(columns={"bloque": "bloque_prueba", "y_real": "proporcion_real",
                                                                         "y_pred": "proporcion_predicha"})
    hecho_pred = hecho_pred[["config", "bloque_prueba", "modelo", "horizonte", "cod_dep", "t_origen", "t_objetivo",
                             "proporcion_real", "proporcion_predicha"]].rename(columns={"t_objetivo": "t"})
    al = pd.read_parquet(PARQUET / "alertas.parquet")
    hecho_al = al.assign(cod_dep=al.dep.map(cod))[["config", "metodo", "cod_dep", "t", "observado", "estadistico", "alerta"]]
    met = pd.read_parquet(PARQUET / "metricas_validacion.parquet")
    mej = pd.read_parquet(PARQUET / "mejora_vs_referencia.parquet")
    imp = pd.read_parquet(PARQUET / "importancia_variables.parquet")
    conc = pd.read_parquet(PARQUET / "concordancia_alertas.parquet")
    tablas = {"dim_departamento": dim_dep, "dim_semana": dim_sem, "hecho_serie": hecho_serie, "hecho_prediccion": hecho_pred,
              "hecho_alerta": hecho_al, "hecho_metrica": met, "hecho_mejora": mej, "hecho_importancia": imp,
              "hecho_concordancia": conc}
    ver = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    carpeta = PARQUET / "versiones" / ver
    carpeta.mkdir(parents=True, exist_ok=True)
    for n, t in tablas.items():
        t.to_parquet(carpeta / f"{n}.parquet", index=False)
    manif = {"version": ver, "generado": dt.datetime.now().isoformat(timespec="seconds"),
             "entrada": {"serie_departamento_semanal.csv": sha256(SALIDAS / "serie_departamento_semanal.csv")},
             "filas": {n: int(len(t)) for n, t in tablas.items()},
             "parametros": {k: (list(v) if isinstance(v, (tuple, range)) else v) for k, v in vars(config).items()
                            if k.isupper() and isinstance(v, (int, float, tuple, list, dict, str)) and k != "DEPARTAMENTOS"},
             "aviso": "Resultados de validación con reglas y parámetros provisionales; no son desempeño en producción."}
    (carpeta / "manifiesto.json").write_text(json.dumps(manif, ensure_ascii=False, indent=1, default=str), encoding="utf8")
    actual = PARQUET / "actual"
    shutil.rmtree(actual, ignore_errors=True)
    shutil.copytree(carpeta, actual)
    log.info("versión %s exportada: %s", ver, manif["filas"])


if __name__ == "__main__":
    main()
