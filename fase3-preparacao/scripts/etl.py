#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preparação de Dados - Fase 3 CRISP-DM
Projeto Extensionista - Microdados ENEM 2023

Objetivo: Processar o CSV bruto em chunks, calcular a abstenção agregada e
exportar um arquivo Parquet otimizado apenas com os candidatos válidos, já com
as notas por área, indicadores socioeconômicos normalizados e o tipo de escola.

Estrutura de pastas (raiz do repositório = coletaT3/):
    data/MICRODADOS_ENEM_2023.csv                      <- entrada (não versionada)
    fase3-preparacao/scripts/etl.py                    <- este arquivo
    fase3-preparacao/outputs/dados_preparados/         <- saídas
"""

import os
import sys
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuração de Diretórios e Constantes
# ----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)            # fase3-preparacao/
REPO_ROOT = os.path.dirname(PROJ_DIR)            # coletaT3/
CSV_PATH = os.path.join(REPO_ROOT, "data", "MICRODADOS_ENEM_2023.csv")
OUT_DIR = os.path.join(PROJ_DIR, "outputs", "dados_preparados")
os.makedirs(OUT_DIR, exist_ok=True)

ENCODING = "latin-1"
SEP = ";"
CHUNKSIZE = 500_000

# Escopo das colunas
COLS_NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
COLS_PRESENCA = ["TP_PRESENCA_CN", "TP_PRESENCA_CH", "TP_PRESENCA_LC", "TP_PRESENCA_MT"]
COLS_SOCIO = ["Q001", "Q002", "Q005", "Q006", "Q025"]  # Q025 = Internet
COLS_LOCAL = ["SG_UF_PROVA"]
COLS_ESCOLA = ["TP_ESCOLA"]                       # 1=Não respondeu, 2=Pública, 3=Privada
USECOLS = COLS_NOTAS + COLS_PRESENCA + COLS_SOCIO + COLS_LOCAL + COLS_ESCOLA

DTYPES = {c: "float32" for c in COLS_NOTAS}
for c in COLS_PRESENCA + COLS_SOCIO + COLS_LOCAL + COLS_ESCOLA:
    DTYPES[c] = "string"

# ----------------------------------------------------------------------------
# Dicionários de Normalização
# ----------------------------------------------------------------------------
MAP_ESCOLARIDADE = {
    "A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": np.nan
}

# Ponto médio de cada faixa de renda (Q006), em R$.
# OBS metodológica: a faixa "A" (nenhuma renda) recebe 0,0; logo a renda per
# capita também é 0 para todos os candidatos dessa faixa — limitação conhecida.
MAP_RENDA_MEDIA = {
    "A": 0.0, "B": 660.0, "C": 1650.0, "D": 2310.0, "E": 2970.0, "F": 3630.0,
    "G": 4620.0, "H": 5940.0, "I": 7260.0, "J": 8580.0, "K": 9900.0, "L": 11220.0,
    "M": 12540.0, "N": 14520.0, "O": 17820.0, "P": 23100.0, "Q": 26400.0,
}

MAP_INTERNET = {"A": "Não", "B": "Sim"}
MAP_ESCOLA = {"2": "Pública", "3": "Privada"}  # "1" (Não respondeu) -> NaN

# ----------------------------------------------------------------------------
# Pipeline de Processamento
# ----------------------------------------------------------------------------
def preparar_bases():
    if not os.path.exists(CSV_PATH):
        print(f"ERRO: arquivo não encontrado em {CSV_PATH}")
        print("      Baixe os microdados do ENEM 2023 e coloque o CSV em data/.")
        sys.exit(1)

    print("Iniciando a preparação das bases para o Dashboard...")

    # Dicionários para agregação e lista para os dataframes válidos
    total_por_renda = {}
    faltas_por_renda = {}
    partes_validas = []

    # Contadores globais (rastreabilidade / relatório)
    total_registros = 0
    total_faltou = 0
    total_escola_respondida = 0

    reader = pd.read_csv(
        CSV_PATH, sep=SEP, encoding=ENCODING, usecols=USECOLS,
        dtype=DTYPES, chunksize=CHUNKSIZE,
    )

    for i, chunk in enumerate(reader, 1):
        total_registros += len(chunk)

        # 1. Identificar quem faltou/foi eliminado em qualquer prova
        chunk["faltou_alguma"] = chunk[COLS_PRESENCA].isin(["0", "2"]).any(axis=1)
        total_faltou += int(chunk["faltou_alguma"].sum())
        total_escola_respondida += int(chunk["TP_ESCOLA"].isin(["2", "3"]).sum())

        # 2. Atualizar contadores globais de abstenção por renda (Dataset 1)
        for renda, count in chunk["Q006"].value_counts(dropna=True).items():
            total_por_renda[renda] = total_por_renda.get(renda, 0) + count

        for renda, count in chunk.loc[chunk["faltou_alguma"], "Q006"].value_counts(dropna=True).items():
            faltas_por_renda[renda] = faltas_por_renda.get(renda, 0) + count

        # 3. Filtrar apenas candidatos válidos e aplicar transformações (Dataset 2)
        validos = chunk.loc[~chunk["faltou_alguma"]].copy()

        validos["renda_media"] = validos["Q006"].map(MAP_RENDA_MEDIA).astype("float32")
        validos["renda_per_capita"] = (
            validos["renda_media"] / pd.to_numeric(validos["Q005"], errors="coerce")
        ).astype("float32")
        validos["esc_pai"] = validos["Q001"].map(MAP_ESCOLARIDADE).astype("float32")
        validos["esc_mae"] = validos["Q002"].map(MAP_ESCOLARIDADE).astype("float32")
        validos["tem_internet"] = validos["Q025"].map(MAP_INTERNET).astype("category")
        validos["tipo_escola"] = validos["TP_ESCOLA"].map(MAP_ESCOLA).astype("category")
        validos["media_geral"] = validos[COLS_NOTAS].mean(axis=1).astype("float32")

        cols_finais = (
            ["SG_UF_PROVA", "Q006", "renda_media", "renda_per_capita",
             "esc_pai", "esc_mae", "tem_internet", "tipo_escola", "media_geral"]
            + COLS_NOTAS
        )

        partes_validas.append(validos[cols_finais])
        print(f"  Processado chunk {i:>2}... (acumulado: {total_registros:,} registros)")

    # =========================================================================
    # Exportação 1: Agregado de Abstenção por Renda (CSV super leve)
    # =========================================================================
    df_abstencao = pd.DataFrame({
        "Q006": list(total_por_renda.keys()),
        "total_inscritos": list(total_por_renda.values()),
        "total_faltas": [faltas_por_renda.get(k, 0) for k in total_por_renda.keys()]
    }).sort_values("Q006")

    df_abstencao["taxa_abstencao_pct"] = (
        df_abstencao["total_faltas"] / df_abstencao["total_inscritos"]
    ) * 100

    out_abstencao = os.path.join(OUT_DIR, "taxa_abstencao_renda.csv")
    df_abstencao.to_csv(out_abstencao, index=False)
    print(f"\n[OK] Base de abstenção salva: {out_abstencao}")

    # =========================================================================
    # Exportação 2: Candidatos Válidos (Parquet otimizado)
    # =========================================================================
    df_final = pd.concat(partes_validas, ignore_index=True)
    df_final["SG_UF_PROVA"] = df_final["SG_UF_PROVA"].astype("category")
    df_final["Q006"] = df_final["Q006"].astype("category")

    out_parquet = os.path.join(OUT_DIR, "candidatos_validos_fase3.parquet")
    df_final.to_parquet(out_parquet, index=False, engine="pyarrow")

    # =========================================================================
    # Log de rastreabilidade (útil para o relatório)
    # =========================================================================
    n_validos = len(df_final)
    pct_validos = n_validos / total_registros * 100 if total_registros else 0
    pct_faltou = total_faltou / total_registros * 100 if total_registros else 0
    pct_escola = total_escola_respondida / total_registros * 100 if total_registros else 0
    nulos_esc_pai = int(df_final["esc_pai"].isna().sum())
    nulos_esc_mae = int(df_final["esc_mae"].isna().sum())

    print(f"[OK] Base de candidatos válidos salva: {out_parquet}")
    print("\n--- Rastreabilidade do ETL ---")
    print(f"Total de registros brutos:         {total_registros:,}")
    print(f"Faltaram/eliminados (descartados): {total_faltou:,} ({pct_faltou:.2f}%)")
    print(f"Candidatos válidos exportados:     {n_validos:,} ({pct_validos:.2f}%)")
    print(f"Responderam tipo de escola:        {total_escola_respondida:,} ({pct_escola:.2f}%)")
    print(f"Nulos em esc_pai / esc_mae:        {nulos_esc_pai:,} / {nulos_esc_mae:,}")
    print(f"Consumo final de RAM (Parquet):    {df_final.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print("\n=== Preparação Concluída ===")


if __name__ == "__main__":
    preparar_bases()
