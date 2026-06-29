# Análise dos Microdados do ENEM 2023 — Projeto Extensionista (PUCRS)

**Disciplina:** Coleta, Preparação e Análise de Dados · Profª Katherine Bianchini Esper
**Autores:** Bernardo Alves · Guilherme Bohm · Lucas Matos

## Questão de pesquisa

> Como a **renda familiar** e o **nível de escolaridade dos pais** impactam o desempenho dos
> candidatos nas provas do ENEM 2023?

Projeto desenvolvido segundo a metodologia **CRISP-DM**, em três fases (Compreensão do Negócio,
Compreensão dos Dados e Preparação dos Dados + Resultados).

## Estrutura do repositório

```
coletaT3/
├── fase2-compreensao/      # EDA da Fase 2 (trazida do trabalho anterior, mantida separada)
│   ├── scripts/eda_fase2.py
│   └── outputs/{figuras,tabelas}/
├── fase3-preparacao/       # Preparação dos dados + dashboard (Fase 3)
│   ├── scripts/etl.py      # pipeline de preparação (CSV bruto -> Parquet)
│   ├── scripts/app.py      # dashboard Streamlit
│   ├── assets/             # GeoJSON dos estados (uso offline)
│   └── outputs/dados_preparados/   # saídas do ETL (não versionadas)
├── relatorio/              # relatório CRISP-DM consolidado em LaTeX (3 fases)
├── docs/                   # PDFs de referência, dicionário de variáveis, enunciado
├── data/                   # microdados (NÃO versionados — ver abaixo)
├── requirements.txt
└── GUIA_IMPLEMENTACAO.md   # roteiro de implementação/checklist
```

## Pré-requisito de dados

Os microdados do ENEM (~1,7 GB) **não são versionados**. Baixe em
<https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem> e coloque o arquivo
`MICRODADOS_ENEM_2023.csv` em `data/`.

## Como rodar

```bash
# 1. Ambiente
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Preparação dos dados (lê data/MICRODADOS_ENEM_2023.csv em chunks; ~3 min)
python fase3-preparacao/scripts/etl.py

# 3. Dashboard interativo
streamlit run fase3-preparacao/scripts/app.py
# abra http://localhost:8501
```

## O dashboard (8 abas)

1. **📍 Mapa de Desempenho** — coroplético de média/renda por estado.
2. **🔗 Correlação** — heatmap de Pearson e correlações por área de prova (quantifica a pergunta).
3. **🚪 Taxa de Abstenção** — abstenção por faixa de renda.
4. **🧬 Escolaridade dos Pais** — heatmap pai×mãe + média por nível de escolaridade.
5. **🌐 Exclusão Digital** — notas por renda, com/sem internet.
6. **💰 Renda Per Capita** — dispersão renda per capita × nota.
7. **🏫 Pública × Privada** — grupo de controle por tipo de escola.
8. **📚 Notas por Área** — sensibilidade de cada prova à renda.

Filtros globais (UF, faixa de renda, internet, tipo de escola) na barra lateral recortam todas as abas.

## Principais resultados

- **2.678.264** candidatos válidos (68,08% do total); **31,92%** faltaram/foram eliminados.
- Correlação **positiva e moderada** com a média geral: renda ≈ 0,40; escolaridade do pai ≈ 0,37.
- Efeito mais forte em **Matemática** e mais fraco na **Redação**.
- A abstenção é maior nas faixas de renda mais baixas.
- Escola privada supera a pública em todas as faixas de renda (limitação: só 35,6% informaram o tipo).
