"""Etapa 4. Figuras 2 y 3 del Capítulo 5 a partir de las series de la etapa 3.

Entrada : SALIDAS/serie_nacional_semanal.csv, SALIDAS/proporcion_departamento_anio.csv
Salida  : SALIDAS/Figura_2_serie_nacional_2020_2025.png, SALIDAS/Figura_3_proporcion_departamento_anio_2020_2025.png
La Figura 1 (arquitectura) es un diagrama conceptual y no se genera con datos.
Colores: azul para la proporción (variable de interés), grises para las variables de contexto;
escala secuencial de un solo tono en el mapa de calor.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from config import SALIDAS

AZUL, GRIS, GRIS_OSC = "#2a78d6", "#9a9a94", "#4b4b48"
NOMBRES = {"BOGOTA": "Bogotá, D. C.", "VALLE": "Valle del Cauca", "GUAJIRA": "La Guajira", "NORTE SANTANDER": "Norte de Santander",
           "SAN ANDRES": "San Andrés y Providencia", "NARIÑO": "Nariño", "QUINDIO": "Quindío", "CORDOBA": "Córdoba",
           "BOLIVAR": "Bolívar", "ATLANTICO": "Atlántico", "BOYACA": "Boyacá", "CAQUETA": "Caquetá", "CHOCO": "Chocó",
           "GUAINIA": "Guainía", "VAUPES": "Vaupés"}
fmt = lambda x, n=1: f"{x:.{n}f}".replace(".", ",")

# ---------------- Figura 2
n = pd.read_csv(SALIDAS / "serie_nacional_semanal.csv").sort_values(["año_f", "semana"]).reset_index(drop=True)
n["t"] = np.arange(len(n))
ini = n.groupby("año_f").t.min()
fin2021 = n[n.año_f == 2021].t.max()
fig, ax = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.4, 1, 1]})
ax[0].plot(n.t, n.p, color=AZUL, lw=2); ax[0].set_ylabel("Proporción de consultas por IRA (%)")
ax[1].bar(n.t, n.tot / 1e6, color=GRIS, width=0.8); ax[1].set_ylabel("Consultas totales (millones por semana)")
ax[2].plot(n.t, n.sedes, color=GRIS_OSC, lw=2); ax[2].set_ylabel("Sedes que reportan (n.º por semana)")
for a_ in ax:
    a_.axvspan(0, fin2021, color="#f0efeb", zorder=0)
    a_.set_xticks(ini.values); a_.grid(axis="y", color="#e3e3e3"); a_.set_axisbelow(True)
    a_.spines[["top", "right"]].set_visible(False)
ax[0].text(ini[2021] + 8, ax[0].get_ylim()[1] * 0.97, "2020-2021 (sombreado)", color=GRIS_OSC, va="top")
ax[2].set_xticklabels([str(a) for a in ini.index]); ax[2].set_xlabel("Año epidemiológico")
fig.tight_layout(); fig.savefig(SALIDAS / "Figura_2_serie_nacional_2020_2025.png", dpi=200); plt.close(fig)

# ---------------- Figura 3
an = pd.read_csv(SALIDAS / "proporcion_departamento_anio.csv")
P = an.pivot(index="dep", columns="año_f", values="p")
orden = an.groupby("dep").tot.sum().sort_values(ascending=False).index      # por volumen de consultas
P = P.loc[orden]
cmap = LinearSegmentedColormap.from_list("sec", ["#e8f0fb", "#2a78d6", "#12457f"])
fig, ax = plt.subplots(figsize=(7.2, 10))
im = ax.imshow(P.values, aspect="auto", cmap=cmap, vmin=2, vmax=P.values.max())
ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns); ax.xaxis.tick_top()
ax.set_yticks(range(P.shape[0])); ax.set_yticklabels([NOMBRES.get(d, d.title()) for d in P.index])
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        val = P.values[i, j]
        ax.text(j, i, fmt(val), ha="center", va="center", fontsize=8, color="white" if val > 9 else "#222")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.03); cb.set_label("Proporción anual de consultas por IRA (%)")
fig.tight_layout(); fig.savefig(SALIDAS / "Figura_3_proporcion_departamento_anio_2020_2025.png", dpi=200); plt.close(fig)
