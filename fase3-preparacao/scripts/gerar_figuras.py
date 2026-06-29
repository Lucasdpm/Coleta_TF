#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera as figuras de RESULTADO da Fase 3 (a partir do Parquet preparado) usadas no
relatório LaTeX. Saída: relatorio/assets/.

Uso: python fase3-preparacao/scripts/gerar_figuras.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(PROJ_DIR)
PARQUET = os.path.join(PROJ_DIR, "outputs", "dados_preparados", "candidatos_validos_fase3.parquet")
OUT = os.path.join(REPO_ROOT, "relatorio", "assets")
os.makedirs(OUT, exist_ok=True)

ORDEM = list("ABCDEFGHIJKLMNOPQ")
COLS_NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
ROT = {"NU_NOTA_CN": "Ciências Nat.", "NU_NOTA_CH": "Ciências Hum.",
       "NU_NOTA_LC": "Linguagens", "NU_NOTA_MT": "Matemática", "NU_NOTA_REDACAO": "Redação"}

sns.set_theme(style="whitegrid", font_scale=1.0)
df = pd.read_parquet(PARQUET)

# 1. Heatmap de correlação (quantificação — núcleo da pergunta de pesquisa)
cols = ["media_geral", "renda_media", "renda_per_capita", "esc_pai", "esc_mae"]
rot = {"media_geral": "Média Geral", "renda_media": "Renda Média",
       "renda_per_capita": "Renda p/ capita", "esc_pai": "Esc. Pai", "esc_mae": "Esc. Mãe"}
mat = df[cols].corr().rename(index=rot, columns=rot)
plt.figure(figsize=(6.5, 5.2))
sns.heatmap(mat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
            square=True, cbar_kws={"label": "Correlação de Pearson"})
plt.title("Correlação entre indicadores socioeconômicos e desempenho")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fase3_correlacao.png"), dpi=150)
plt.close()

# 2. Pública × Privada por faixa de renda
df_esc = df.dropna(subset=["tipo_escola"])
g = df_esc.groupby(["Q006", "tipo_escola"], observed=True)["media_geral"].mean().reset_index()
plt.figure(figsize=(8, 4.5))
sns.barplot(data=g, x="Q006", y="media_geral", hue="tipo_escola", order=ORDEM,
            palette={"Pública": "#DD8452", "Privada": "#55A868"})
plt.xlabel("Faixa de renda (A → Q)")
plt.ylabel("Média geral")
plt.title("Desempenho por faixa de renda: escola pública × privada")
plt.legend(title="Tipo de escola")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fase3_publica_privada.png"), dpi=150)
plt.close()

# 3. Notas por área ao longo da renda
g2 = df.groupby("Q006", observed=True)[COLS_NOTAS].mean().reindex(ORDEM).reset_index()
plt.figure(figsize=(8, 4.5))
for c in COLS_NOTAS:
    plt.plot(g2["Q006"], g2[c], marker="o", label=ROT[c])
plt.xlabel("Faixa de renda (A → Q)")
plt.ylabel("Nota média")
plt.title("Sensibilidade de cada área de conhecimento à renda")
plt.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fase3_notas_por_area.png"), dpi=150)
plt.close()

print("Figuras da Fase 3 geradas em:", OUT)
for f in ["fase3_correlacao.png", "fase3_publica_privada.png", "fase3_notas_por_area.png"]:
    print("  -", f)
