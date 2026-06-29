#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Questao de pesquisa:
    Como a renda familiar (Q006) e a escolaridade dos pais (Q001/Q002)
    impactam o desempenho dos candidatos nas provas do ENEM?

Caracteristicas do dataset:
    - ~1.69 GB, 3.933.955 registros, 76 colunas
    - separador ';'  | encoding 'latin-1'  (UTF-8)

Estrategia de memoria:
    - usecols: carrega apenas as colunas do escopo
    - leitura em chunks: nunca segura o arquivo inteiro na RAM
    - 1a passada (todos os registros): contagens de problemas (faltas, status redacao, nulos)
    - 2a etapa: subconjunto de candidatos validos (presentes) p/ estatisticas, correlacoes e graficos

Saidas:
    outputs/tabelas/*.csv   -> tabelas
    outputs/figuras/*.png   -> boxplots e distribuicoes
"""

import os
import sys
import textwrap

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------------
# Configuracao
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "microdados_enem_2023", "DADOS", "MICRODADOS_ENEM_2023.csv")
OUT_TAB = os.path.join(BASE_DIR, "outputs", "tabelas")
OUT_FIG = os.path.join(BASE_DIR, "outputs", "figuras")
os.makedirs(OUT_TAB, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

ENCODING = "latin-1"
SEP = ";"
CHUNKSIZE = 500_000

# Colunas estritamente necessarias para o escopo (usecols economiza memoria)
COLS_NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
COLS_PRESENCA = ["TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC", "TP_PRESENCA_MT"]
COLS_SOCIO = ["Q001", "Q002", "Q005", "Q006"]
COLS_CONTROLE = ["TP_ESCOLA", "TP_STATUS_REDACAO"]
USECOLS = COLS_NOTAS + COLS_PRESENCA + COLS_SOCIO + COLS_CONTROLE

# Tipos: notas como float (tem nulos), restante como string p/ mapear depois
DTYPES = {c: "float32" for c in COLS_NOTAS}
for c in COLS_PRESENCA + COLS_CONTROLE + COLS_SOCIO:
    DTYPES[c] = "string"

# ----------------------------------------------------------------------------
# Dicionarios de mapeamento (do Dicionario_Microdados_Enem_2023)
# ----------------------------------------------------------------------------
MAP_PRESENCA = {"0": "Faltou", "1": "Presente", "2": "Eliminado"}

MAP_ESCOLA = {"1": "Nao respondeu", "2": "Publica", "3": "Privada"}

MAP_STATUS_REDACAO = {
    "1": "Sem problemas", "2": "Anulada", "3": "Copia Texto Motivador",
    "4": "Em Branco", "6": "Fuga ao tema", "7": "Nao atendimento ao tipo textual",
    "8": "Texto insuficiente", "9": "Parte desconectada",
}

# Escolaridade dos pais (Q001/Q002): A..H -> ordinal 0..7 (H="Nao sei" tratado como NaN)
MAP_ESCOLARIDADE = {
    "A": 0,  # Nunca estudou
    "B": 1,  # Fundamental incompleto (ate 4a/5o)
    "C": 2,  # Fundamental incompleto (ate 8a/9o)
    "D": 3,  # Fundamental completo
    "E": 4,  # Medio completo
    "F": 5,  # Superior completo
    "G": 6,  # Pos-graduacao
    "H": np.nan,  # Nao sei
}
LABELS_ESCOLARIDADE = {
    0: "Nunca estudou", 1: "Fund. I incompleto", 2: "Fund. II incompleto",
    3: "Fundamental completo", 4: "Medio completo", 5: "Superior completo",
    6: "Pos-graduacao",
}

# Renda Q006: A..Q -> ponto medio da faixa em R$ (faixas do dicionario 2023).
# Faixas abertas usam aproximacao: A=0; ultima (Q) usa o piso (26.400).
MAP_RENDA_MEDIA = {
    "A": 0.0, "B": 660.0, "C": 1650.0, "D": 2310.0, "E": 2970.0, "F": 3630.0,
    "G": 4620.0, "H": 5940.0, "I": 7260.0, "J": 8580.0, "K": 9900.0, "L": 11220.0,
    "M": 12540.0, "N": 14520.0, "O": 17820.0, "P": 23100.0, "Q": 26400.0,
}
# Ordem das faixas de renda para eixos de grafico
ORDEM_RENDA = list("ABCDEFGHIJKLMNOPQ")


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# 1a PASSADA: contagens de problemas sobre TODOS os registros (memoria O(1))
# ----------------------------------------------------------------------------
def primeira_passada():
    log("\n=== 1a passada: varredura completa (contagem de problemas) ===")

    total = 0
    presenca_counts = {c: {} for c in COLS_PRESENCA}
    status_red_counts = {}
    escola_counts = {}
    notas_nulas = {c: 0 for c in COLS_NOTAS}
    socio_faltante = {c: 0 for c in COLS_SOCIO}   # vazio/branco
    socio_naosei = {"Q001": 0, "Q002": 0}          # categoria "H" = Nao sei
    # candidatos presentes em TODAS as 4 provas objetivas
    presentes_todas = 0

    reader = pd.read_csv(
        CSV_PATH, sep=SEP, encoding=ENCODING, usecols=USECOLS,
        dtype=DTYPES, chunksize=CHUNKSIZE,
    )
    for i, chunk in enumerate(reader, 1):
        total += len(chunk)

        for c in COLS_PRESENCA:
            vc = chunk[c].value_counts(dropna=False)
            for k, v in vc.items():
                presenca_counts[c][k] = presenca_counts[c].get(k, 0) + int(v)

        for k, v in chunk["TP_STATUS_REDACAO"].value_counts(dropna=False).items():
            status_red_counts[k] = status_red_counts.get(k, 0) + int(v)

        for k, v in chunk["TP_ESCOLA"].value_counts(dropna=False).items():
            escola_counts[k] = escola_counts.get(k, 0) + int(v)

        for c in COLS_NOTAS:
            notas_nulas[c] += int(chunk[c].isna().sum())

        for c in COLS_SOCIO:
            socio_faltante[c] += int(chunk[c].isna().sum())
        for c in ("Q001", "Q002"):
            socio_naosei[c] += int((chunk[c] == "H").sum())

        presentes_todas += int((chunk[COLS_PRESENCA].eq("1").all(axis=1)).sum())

        log(f"  chunk {i:>2}: {total:,} registros lidos")

    # ---- grava tabelas da 1a passada ----
    log(f"\nTotal de registros: {total:,}")

    # Presenca
    rows = []
    for c in COLS_PRESENCA:
        for cod, lab in MAP_PRESENCA.items():
            n = presenca_counts[c].get(cod, 0)
            rows.append({"prova": c, "codigo": cod, "situacao": lab,
                         "n": n, "pct": round(100 * n / total, 2)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_TAB, "presenca.csv"), index=False)

    # Status redacao
    rows = []
    for cod, n in sorted(status_red_counts.items(), key=lambda x: str(x[0])):
        lab = MAP_STATUS_REDACAO.get(str(cod), "(vazio/desconhecido)")
        rows.append({"codigo": cod, "status": lab, "n": int(n),
                     "pct": round(100 * n / total, 2)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_TAB, "status_redacao.csv"), index=False)

    # Tipo de escola
    rows = []
    for cod, n in escola_counts.items():
        lab = MAP_ESCOLA.get(str(cod), "(vazio/desconhecido)")
        rows.append({"codigo": cod, "tipo_escola": lab, "n": int(n),
                     "pct": round(100 * n / total, 2)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_TAB, "tipo_escola.csv"), index=False)

    # Nulos
    rows = [{"coluna": c, "nulos": notas_nulas[c],
             "pct_nulos": round(100 * notas_nulas[c] / total, 2)} for c in COLS_NOTAS]
    for c in COLS_SOCIO:
        rows.append({"coluna": c, "nulos": socio_faltante[c],
                     "pct_nulos": round(100 * socio_faltante[c] / total, 2)})
    for c in ("Q001", "Q002"):
        rows.append({"coluna": f"{c} (=H 'Nao sei')", "nulos": socio_naosei[c],
                     "pct_nulos": round(100 * socio_naosei[c] / total, 2)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_TAB, "valores_faltantes.csv"), index=False)

    resumo = {
        "total_registros": total,
        "presentes_em_todas_objetivas": presentes_todas,
        "pct_presentes_em_todas": round(100 * presentes_todas / total, 2),
    }
    pd.DataFrame([resumo]).to_csv(os.path.join(OUT_TAB, "resumo_geral.csv"), index=False)
    log(f"Presentes em todas as 4 objetivas: {presentes_todas:,} "
        f"({resumo['pct_presentes_em_todas']}%)")

    return total


# ----------------------------------------------------------------------------
# 2a ETAPA: subconjunto de candidatos validos p/ stats, correlacoes e graficos
# ----------------------------------------------------------------------------
def segunda_etapa(total):
    log("\n=== 2a etapa: subconjunto de candidatos validos (presentes) ===")

    partes = []
    reader = pd.read_csv(
        CSV_PATH, sep=SEP, encoding=ENCODING, usecols=USECOLS,
        dtype=DTYPES, chunksize=CHUNKSIZE,
    )
    for i, chunk in enumerate(reader, 1):
        # candidato valido = presente nas 4 objetivas e com nota de redacao
        mask = chunk[COLS_PRESENCA].eq("1").all(axis=1) & chunk["NU_NOTA_REDACAO"].notna()
        sub = chunk.loc[mask, COLS_NOTAS + COLS_SOCIO + ["TP_ESCOLA"]].copy()
        partes.append(sub)
        log(f"  chunk {i:>2}: +{len(sub):,} validos")

    df = pd.concat(partes, ignore_index=True)
    del partes
    log(f"Total de candidatos validos: {len(df):,}")

    # ---- engenharia de variaveis ----
    df["renda_media"] = df["Q006"].map(MAP_RENDA_MEDIA)
    df["Q005_num"] = pd.to_numeric(df["Q005"], errors="coerce")
    df["renda_per_capita"] = df["renda_media"] / df["Q005_num"]
    df["esc_pai"] = df["Q001"].map(MAP_ESCOLARIDADE)
    df["esc_mae"] = df["Q002"].map(MAP_ESCOLARIDADE)
    df["esc_pais_max"] = df[["esc_pai", "esc_mae"]].max(axis=1)
    df["media_geral"] = df[COLS_NOTAS].mean(axis=1)
    df["tipo_escola"] = df["TP_ESCOLA"].map(MAP_ESCOLA)

    # ---- estatisticas descritivas das notas ----
    desc = df[COLS_NOTAS + ["media_geral", "renda_media",
                            "renda_per_capita"]].describe().round(2)
    desc.to_csv(os.path.join(OUT_TAB, "estatisticas_descritivas.csv"))
    log("\nEstatisticas descritivas (notas):")
    log(desc[COLS_NOTAS].to_string())

    # ---- correlacoes iniciais ----
    cols_corr = COLS_NOTAS + ["media_geral", "renda_media",
                              "renda_per_capita", "esc_pai", "esc_mae", "esc_pais_max"]
    corr = df[cols_corr].corr(method="pearson").round(3)
    corr.to_csv(os.path.join(OUT_TAB, "correlacoes.csv"))
    log("\nCorrelacao da media_geral com indicadores socioeconomicos:")
    log(corr["media_geral"][["renda_media", "renda_per_capita",
                             "esc_pai", "esc_mae", "esc_pais_max"]].to_string())

    # ---- media de nota por faixa de renda ----
    g = (df.groupby("Q006")["media_geral"]
           .agg(["count", "mean", "median", "std"]).round(2)
           .reindex(ORDEM_RENDA).dropna(how="all"))
    g.to_csv(os.path.join(OUT_TAB, "media_por_faixa_renda.csv"))

    # ---- media por faixa de renda x tipo de escola (grupo de controle) ----
    pub_priv = df[df["tipo_escola"].isin(["Publica", "Privada"])]
    tab = (pub_priv.groupby(["Q006", "tipo_escola"])["media_geral"]
                   .mean().round(2).unstack().reindex(ORDEM_RENDA).dropna(how="all"))
    tab.to_csv(os.path.join(OUT_TAB, "media_renda_x_escola.csv"))

    gerar_graficos(df, pub_priv, corr)
    return df


# ----------------------------------------------------------------------------
# Graficos
# ----------------------------------------------------------------------------
def gerar_graficos(df, pub_priv, corr):
    log("\n=== Gerando graficos ===")
    sns.set_theme(style="whitegrid")

    # 1) Boxplot: media geral por faixa de renda
    plt.figure(figsize=(13, 6))
    sns.boxplot(data=df, x="Q006", y="media_geral", order=ORDEM_RENDA,
                showfliers=False, color="#4C72B0")
    plt.title("Distribuicao da media geral por faixa de renda familiar (Q006)")
    plt.xlabel("Faixa de renda (A = nenhuma  ->  Q = acima de R$ 26.400)")
    plt.ylabel("Media geral das 5 notas")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "box_media_por_renda.png"), dpi=130)
    plt.close()

    # 2) Boxplot: renda x tipo de escola (grupo de controle)
    plt.figure(figsize=(14, 6))
    sns.boxplot(data=pub_priv, x="Q006", y="media_geral", hue="tipo_escola",
                order=ORDEM_RENDA, showfliers=False,
                palette={"Publica": "#DD8452", "Privada": "#55A868"})
    plt.title("Media geral por faixa de renda: escola publica vs. privada")
    plt.xlabel("Faixa de renda (Q006)")
    plt.ylabel("Media geral das 5 notas")
    plt.legend(title="Tipo de escola")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "box_renda_x_escola.png"), dpi=130)
    plt.close()

    # 3) Boxplot: media geral por escolaridade do pai
    dfp = df.dropna(subset=["esc_pai"]).copy()
    dfp["esc_pai_lab"] = dfp["esc_pai"].map(LABELS_ESCOLARIDADE)
    ordem_lab = [LABELS_ESCOLARIDADE[k] for k in sorted(LABELS_ESCOLARIDADE)]
    plt.figure(figsize=(13, 6))
    sns.boxplot(data=dfp, x="esc_pai_lab", y="media_geral", order=ordem_lab,
                showfliers=False, color="#8172B3")
    plt.title("Media geral por escolaridade do pai (Q001)")
    plt.xlabel("Escolaridade do pai")
    plt.ylabel("Media geral das 5 notas")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "box_media_por_esc_pai.png"), dpi=130)
    plt.close()

    # 4) Histograma das 5 notas
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.ravel(), COLS_NOTAS):
        sns.histplot(df[c].dropna(), bins=60, ax=ax, color="#4C72B0")
        ax.set_title(c)
        ax.set_xlabel("nota")
    axes.ravel()[-1].axis("off")
    fig.suptitle("Distribuicao das notas (candidatos validos)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "hist_notas.png"), dpi=130)
    plt.close()

    # 5) Heatmap de correlacao
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, cbar_kws={"shrink": 0.8})
    plt.title("Matriz de correlacao (notas x socioeconomico)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIG, "heatmap_correlacao.png"), dpi=130)
    plt.close()

    log("Graficos salvos em outputs/figuras/")


# ----------------------------------------------------------------------------
def main():
    if not os.path.exists(CSV_PATH):
        log(f"ERRO: arquivo nao encontrado: {CSV_PATH}")
        sys.exit(1)
    log(textwrap.dedent(f"""
        EDA Fase 2 - ENEM 2023
        arquivo : {CSV_PATH}
        colunas : {len(USECOLS)} (usecols)
        chunk   : {CHUNKSIZE:,} linhas
    """))
    total = primeira_passada()
    segunda_etapa(total)
    log("\n=== Concluido. Veja outputs/tabelas e outputs/figuras ===")


if __name__ == "__main__":
    main()
