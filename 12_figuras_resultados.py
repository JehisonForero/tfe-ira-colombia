"""Etapa 12. Figuras de resultados del Capítulo 6 (MAE agrupado, diferencia por departamento, importancia de variables).
Entrada: salidas/metricas_validacion.csv, mae_departamento.csv, importancia_variables.csv. Salida: PNG en salidas/."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import SALIDAS
from utiles import registro

COL = {"ingenuo_estacional": "#8c8c8c", "sarima": "#E69F00", "random_forest": "#0072B2", "gradient_boosting": "#009E73"}
NOM = {"ingenuo_estacional": "Ingenuo estacional", "sarima": "SARIMA", "random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting"}
CFG = {"con_2020_2021": "Con 2020-2021", "sin_2020_2021": "Sin 2020-2021"}

def fig_mae():
    m = pd.read_csv(SALIDAS / "metricas_validacion.csv"); m = m[m.bloque == "agrupado"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    for a, (c, t) in zip(ax, CFG.items()):
        for i, mod in enumerate(NOM):
            v = [m[(m.config == c) & (m.horizonte == h) & (m.modelo == mod)].mae.iloc[0] for h in (1, 2, 4)]
            xs = np.arange(3) + (i - 1.5) * 0.2
            b = a.bar(xs, v, 0.18, color=COL[mod], label=NOM[mod], edgecolor="white", linewidth=1)
            for x, y in zip(xs, v): a.text(x, y + 0.02, f"{y:.2f}".replace(".", ","), ha="center", fontsize=6.5)
        a.set_xticks(range(3)); a.set_xticklabels(["1 semana", "2 semanas", "4 semanas"])
        a.set_title(t, fontsize=10); a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=.25)
    ax[0].set_ylabel("MAE (puntos porcentuales)"); ax[0].set_ylim(0, 1.75)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(SALIDAS / "Figura_resultados_mae.png", dpi=200); plt.close(fig)

def fig_dep():
    d = pd.read_csv(SALIDAS / "mae_departamento.csv"); d = d[d.horizonte == 1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 8), sharey=True)
    orden = d[d.config == "con_2020_2021"].assign(dif=lambda x: 100 * (x.sarima - x.random_forest) / x.sarima).sort_values("dif")
    for a, (c, t) in zip(ax, CFG.items()):
        q = d[d.config == c].set_index("cod_dep").loc[orden.cod_dep]
        dif = 100 * (q.sarima - q.random_forest) / q.sarima
        a.barh(range(len(q)), dif.values, color=np.where(dif.values >= 0, COL["random_forest"], COL["sarima"]))
        a.axvline(0, color="#444", lw=.8); a.set_title(t, fontsize=10); a.grid(axis="x", alpha=.25)
        a.spines[["top", "right"]].set_visible(False); a.set_xlabel("Diferencia de MAE frente a SARIMA (%)")
    ax[0].set_yticks(range(len(orden))); ax[0].set_yticklabels(orden.departamento, fontsize=7)
    fig.text(.5, .005, "Azul: Random Forest con menor MAE que SARIMA; ámbar: SARIMA con menor MAE. Horizonte de 1 semana.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(SALIDAS / "Figura_resultados_departamento.png", dpi=200); plt.close(fig)

def fig_imp():
    i = pd.read_csv(SALIDAS / "importancia_variables.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    grupos = list(i.grupo.unique())[::-1]; cs = {1: "#0072B2", 2: "#56B4E9", 4: "#CC79A7"}
    for a, (c, t) in zip(ax, CFG.items()):
        for k, h in enumerate((1, 2, 4)):
            v = [i[(i.config == c) & (i.horizonte == h) & (i.grupo == g)].aumento_mae.iloc[0] for g in grupos]
            a.barh(np.arange(len(grupos)) + (k - 1) * 0.26, v, 0.24, color=cs[h], label=f"{h} sem.", edgecolor="white")
        a.set_title(t, fontsize=10); a.grid(axis="x", alpha=.25); a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("Aumento del MAE al permutar el grupo (puntos)")
    ax[0].set_yticks(range(len(grupos))); ax[0].set_yticklabels([g.replace(" (fin de año, Semana Santa)", "\n(fin de año, Semana Santa)") for g in grupos], fontsize=7.5)
    ax[0].legend(fontsize=7.5, frameon=False, title="Horizonte", title_fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(SALIDAS / "Figura_resultados_importancia.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    lg = registro("12_figuras_resultados"); fig_mae(); fig_dep(); fig_imp(); lg.info("figuras de resultados escritas")
