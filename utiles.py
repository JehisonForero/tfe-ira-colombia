"""Utilidades comunes: registro (log) de cada ejecución, calendario epidemiológico y festivos."""
import logging
import datetime as dt
import numpy as np
import pandas as pd
from config import LOGS

# Domingo de Pascua de cada año del análisis (calendario gregoriano)
PASCUA = {2020: dt.date(2020, 4, 12), 2021: dt.date(2021, 4, 4), 2022: dt.date(2022, 4, 17),
          2023: dt.date(2023, 4, 9), 2024: dt.date(2024, 3, 31), 2025: dt.date(2025, 4, 20)}


def registro(nombre: str) -> logging.Logger:
    """Logger que escribe en consola y en salidas/log/AAAA-MM-DD_<nombre>.log (trazabilidad, RQNF03)."""
    lg = logging.getLogger(nombre)
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        f = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        for h in (logging.StreamHandler(), logging.FileHandler(LOGS / f"{dt.date.today()}_{nombre}.log", encoding="utf8")):
            h.setFormatter(f); lg.addHandler(h)
    return lg


def inicio_semana_epi(anio: int, semana: int) -> dt.date:
    """Domingo de inicio de la semana epidemiológica (la semana 1 es la primera con al menos 4 días del año)."""
    enero4 = dt.date(anio, 1, 4)
    inicio1 = enero4 - dt.timedelta(days=(enero4.weekday() + 1) % 7)
    return inicio1 + dt.timedelta(weeks=semana - 1)


def calendario(series_ref: pd.DataFrame) -> pd.DataFrame:
    """Índice semanal continuo y banderas de calendario a partir de (año, semana)."""
    c = series_ref[["año_f", "semana"]].drop_duplicates().sort_values(["año_f", "semana"]).reset_index(drop=True)
    c["t"] = np.arange(len(c))
    c["inicio"] = [pd.Timestamp(inicio_semana_epi(a, s)) for a, s in zip(c.año_f, c.semana)]
    n_sem = c.groupby("año_f").semana.transform("max")
    c["sen_sem"] = np.sin(2 * np.pi * c.semana / n_sem)
    c["cos_sem"] = np.cos(2 * np.pi * c.semana / n_sem)
    fin = []
    sant = []
    for ini in c.inicio:
        dias = [ini + pd.Timedelta(days=k) for k in range(7)]
        fin.append(int(any((d.month == 12 and d.day >= 24) or (d.month == 1 and d.day <= 6) for d in dias)))
        # Semana Santa: la semana (dom-sáb) que contiene el Jueves Santo y el Viernes Santo
        sant.append(int(any((d.date() == PASCUA[a] - dt.timedelta(days=3)) for d in dias
                            for a in PASCUA if abs((d.date() - PASCUA[a]).days) < 10)))
    c["fin_anio"] = fin
    c["semana_santa"] = sant
    return c
