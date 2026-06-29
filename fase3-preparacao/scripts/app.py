import os
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ----------------------------------------------------------------------------
# 1. Configuração da Página
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard ENEM 2023",
    layout="wide",
    initial_sidebar_state="expanded",
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SCRIPT_DIR)            # fase3-preparacao/
DIR_DADOS = os.path.join(PROJ_DIR, "outputs", "dados_preparados")
PARQUET_PATH = os.path.join(DIR_DADOS, "candidatos_validos_fase3.parquet")
CSV_ABSTENCAO_PATH = os.path.join(DIR_DADOS, "taxa_abstencao_renda.csv")
GEOJSON_PATH = os.path.join(PROJ_DIR, "assets", "brazil-states.geojson")

ORDEM_RENDA = list("ABCDEFGHIJKLMNOPQ")
COLS_NOTAS = ["NU_NOTA_CN", "NU_NOTA_CH", "NU_NOTA_LC", "NU_NOTA_MT", "NU_NOTA_REDACAO"]
ROTULO_NOTAS = {
    "NU_NOTA_CN": "Ciências da Natureza", "NU_NOTA_CH": "Ciências Humanas",
    "NU_NOTA_LC": "Linguagens", "NU_NOTA_MT": "Matemática",
    "NU_NOTA_REDACAO": "Redação", "media_geral": "Média Geral",
}

# ----------------------------------------------------------------------------
# 2. Carregamento de Dados (com Cache para performance)
# ----------------------------------------------------------------------------
@st.cache_data
def carregar_dados_validos():
    return pd.read_parquet(PARQUET_PATH)


@st.cache_data
def carregar_abstencao():
    return pd.read_csv(CSV_ABSTENCAO_PATH)


@st.cache_data
def carregar_geojson():
    with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


try:
    df_validos = carregar_dados_validos()
    df_abstencao = carregar_abstencao()
    geojson_brasil = carregar_geojson()
except FileNotFoundError:
    st.error(
        "Bases de dados não encontradas. Rode o script de preparação primeiro:\n\n"
        "`python fase3-preparacao/scripts/etl.py`"
    )
    st.stop()
except Exception as e:  # noqa: BLE001 — degradação amigável na apresentação
    st.error(f"Falha ao carregar os dados: {e}")
    st.stop()


# ----------------------------------------------------------------------------
# 3. Sidebar — Filtros globais (aplicados a todas as abas)
# ----------------------------------------------------------------------------
st.sidebar.header("🔎 Filtros")

ufs_disp = sorted(df_validos["SG_UF_PROVA"].dropna().unique().tolist())
ufs_sel = st.sidebar.multiselect("Estado (UF da prova)", ufs_disp, default=[])

rendas_sel = st.sidebar.multiselect(
    "Faixa de renda (Q006)", ORDEM_RENDA, default=[],
    help="A = nenhuma renda · Q = acima de R$ 26.400",
)

internet_sel = st.sidebar.radio("Acesso à internet", ["Todos", "Sim", "Não"], horizontal=True)
escola_sel = st.sidebar.radio("Tipo de escola", ["Todos", "Pública", "Privada"], horizontal=True)

st.sidebar.caption(
    "Os filtros recortam **todas** as abas. A taxa de abstenção é calculada sobre "
    "a base completa (inclui quem faltou) e não responde aos filtros de desempenho."
)


@st.cache_data
def aplicar_filtros(ufs, rendas, internet, escola):
    """Aplica os filtros e retorna uma cópia recortada (cacheada por combinação)."""
    df = df_validos
    mask = pd.Series(True, index=df.index)
    if ufs:
        mask &= df["SG_UF_PROVA"].isin(ufs)
    if rendas:
        mask &= df["Q006"].isin(rendas)
    if internet != "Todos":
        mask &= df["tem_internet"] == internet
    if escola != "Todos":
        mask &= df["tipo_escola"] == escola
    return df.loc[mask].copy()


df_f = aplicar_filtros(tuple(ufs_sel), tuple(rendas_sel), internet_sel, escola_sel)

# ----------------------------------------------------------------------------
# 4. Cabeçalho + KPIs
# ----------------------------------------------------------------------------
st.title("Impacto Socioeconômico no Desempenho do ENEM 2023")
st.markdown("Projeto Extensionista — Coleta, Preparação e Análise de Dados | PUCRS")

if df_f.empty:
    st.warning("Nenhum candidato corresponde aos filtros selecionados. Ajuste os filtros na barra lateral.")
    st.stop()

corr_renda_nota = df_f["renda_media"].corr(df_f["media_geral"])
# Abstenção global (não filtrável por desempenho): total de faltas / inscritos
abst_global = df_abstencao["total_faltas"].sum() / df_abstencao["total_inscritos"].sum() * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Candidatos válidos (filtro)", f"{len(df_f):,}".replace(",", "."))
k2.metric("Média geral", f"{df_f['media_geral'].mean():.1f}")
k3.metric("Correlação renda ↔ nota", f"{corr_renda_nota:.2f}")
k4.metric("Abstenção (base completa)", f"{abst_global:.1f}%")

st.divider()

# ----------------------------------------------------------------------------
# 5. Abas
# ----------------------------------------------------------------------------
tab_mapa, tab_corr, tab_abs, tab_esc, tab_net, tab_renda, tab_escola, tab_area = st.tabs([
    "📍 Mapa de Desempenho",
    "🔗 Correlação",
    "🚪 Taxa de Abstenção",
    "🧬 Escolaridade dos Pais",
    "🌐 Exclusão Digital",
    "💰 Renda Per Capita",
    "🏫 Pública × Privada",
    "📚 Notas por Área",
])

# --- ABA: Mapa Coroplético ---
with tab_mapa:
    st.subheader("Média Geral e Renda Média por Estado")
    df_mapa = (
        df_f.groupby("SG_UF_PROVA", observed=True)[["media_geral", "renda_media"]]
        .mean().reset_index()
    )
    metrica = st.radio(
        "Selecione a métrica para o mapa:",
        ["Média Geral das Notas", "Renda Média (R$)"], horizontal=True,
    )
    col_alvo = "media_geral" if metrica == "Média Geral das Notas" else "renda_media"
    esquema_cores = "Viridis" if metrica == "Média Geral das Notas" else "Plasma"

    fig_mapa = px.choropleth(
        df_mapa, geojson=geojson_brasil, locations="SG_UF_PROVA",
        featureidkey="properties.sigla", color=col_alvo,
        color_continuous_scale=esquema_cores, scope="south america",
        labels={col_alvo: metrica, "SG_UF_PROVA": "Estado"},
    )
    fig_mapa.update_geos(fitbounds="locations", visible=False)
    st.plotly_chart(fig_mapa, width='stretch')
    st.caption(
        "As regiões Sul e Sudeste concentram as maiores médias e rendas, evidenciando o "
        "componente regional da desigualdade educacional medida pelo ENEM."
    )

# --- ABA: Correlação (responde diretamente à pergunta de pesquisa) ---
with tab_corr:
    st.subheader("Correlação entre indicadores socioeconômicos e desempenho")
    st.markdown(
        "Objetivo central do projeto: **quantificar** o quanto renda e escolaridade dos pais "
        "se relacionam com a nota. Coeficiente de Pearson (−1 a 1)."
    )
    cols_corr = ["media_geral", "renda_media", "renda_per_capita", "esc_pai", "esc_mae"]
    rotulos_corr = {
        "media_geral": "Média Geral", "renda_media": "Renda Média",
        "renda_per_capita": "Renda Per Capita", "esc_pai": "Esc. Pai", "esc_mae": "Esc. Mãe",
    }
    mat = df_f[cols_corr].corr().rename(index=rotulos_corr, columns=rotulos_corr)
    fig_corr = px.imshow(
        mat, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
    )
    st.plotly_chart(fig_corr, width='stretch')

    st.markdown("**Correlação de cada indicador com a nota, por área de prova:**")
    linhas = []
    for nota in COLS_NOTAS + ["media_geral"]:
        linhas.append({
            "Área": ROTULO_NOTAS[nota],
            "Renda Média": df_f[nota].corr(df_f["renda_media"]),
            "Renda Per Capita": df_f[nota].corr(df_f["renda_per_capita"]),
            "Esc. Pai": df_f[nota].corr(df_f["esc_pai"]),
            "Esc. Mãe": df_f[nota].corr(df_f["esc_mae"]),
        })
    df_corr_area = pd.DataFrame(linhas).set_index("Área")
    st.dataframe(df_corr_area.style.format("{:.3f}").background_gradient(cmap="Blues"),
                 width="stretch")
    st.caption(
        "A relação é **positiva e moderada**: a renda explica mais a nota de **Matemática** "
        "e menos a de **Redação**. A escolaridade dos pais acompanha o mesmo padrão."
    )

# --- ABA: Taxa de Abstenção ---
with tab_abs:
    st.subheader("Abstenção por Faixa de Renda")
    st.markdown(
        "Candidatos que faltaram ou foram eliminados em pelo menos uma prova, cruzados pela "
        "renda declarada. (Calculado sobre a base completa, não responde aos filtros.)"
    )
    fig_abs = px.bar(
        df_abstencao, x="Q006", y="taxa_abstencao_pct", color="taxa_abstencao_pct",
        color_continuous_scale="Reds",
        labels={"Q006": "Faixa de Renda (A = Nenhuma, Q = +R$26.400)",
                "taxa_abstencao_pct": "Taxa de Abstenção (%)"},
        text_auto=".1f",
    )
    st.plotly_chart(fig_abs, width='stretch')
    st.caption("A abstenção é sistematicamente maior nas faixas de renda mais baixas.")

# --- ABA: Escolaridade dos pais ---
with tab_esc:
    st.subheader("Escolaridade dos Pais vs. Desempenho")
    st.markdown("Escala: 0 = Nunca estudou · 6 = Pós-graduação.")

    df_heat = df_f.dropna(subset=["esc_pai", "esc_mae"])
    # Pré-agregação: evita enviar milhões de pontos ao navegador
    pivot = (
        df_heat.groupby(["esc_pai", "esc_mae"], observed=True)["media_geral"]
        .mean().reset_index()
        .pivot(index="esc_pai", columns="esc_mae", values="media_geral")
        .sort_index(ascending=False)
    )
    fig_heat = px.imshow(
        pivot, text_auto=".0f", color_continuous_scale="Teal", aspect="auto",
        labels={"x": "Escolaridade da Mãe", "y": "Escolaridade do Pai", "color": "Média Geral"},
    )
    st.plotly_chart(fig_heat, width='stretch')

    st.markdown("**Média geral por nível de escolaridade (pai e mãe):**")
    bars = []
    for col, quem in [("esc_pai", "Pai"), ("esc_mae", "Mãe")]:
        g = df_f.dropna(subset=[col]).groupby(col, observed=True)["media_geral"].mean().reset_index()
        g["Responsável"] = quem
        g = g.rename(columns={col: "nivel"})
        bars.append(g)
    df_bars = pd.concat(bars, ignore_index=True)
    fig_bar_esc = px.bar(
        df_bars, x="nivel", y="media_geral", color="Responsável", barmode="group",
        labels={"nivel": "Nível de escolaridade (0–6)", "media_geral": "Média Geral"},
    )
    st.plotly_chart(fig_bar_esc, width='stretch')
    st.caption("A média geral cresce de forma monotônica com a escolaridade dos pais.")

# --- ABA: Internet ---
with tab_net:
    st.subheader("A Internet como Impulsionador")
    st.markdown("Comparativo de notas entre candidatos com e sem acesso à internet, por faixa de renda.")
    # Amostra para não enviar 2,6 M de pontos ao navegador
    df_net = df_f.dropna(subset=["tem_internet"])
    if len(df_net) > 80_000:
        df_net = df_net.sample(80_000, random_state=42)
    fig_box = px.box(
        df_net, x="Q006", y="media_geral", color="tem_internet",
        category_orders={"Q006": ORDEM_RENDA},
        color_discrete_map={"Sim": "#4C72B0", "Não": "#DD8452"},
        labels={"Q006": "Faixa de Renda", "media_geral": "Média Geral", "tem_internet": "Tem Internet?"},
    )
    fig_box.update_traces(boxpoints=False)
    st.plotly_chart(fig_box, width='stretch')
    st.caption("Em todas as faixas, ter internet em casa está associado a notas mais altas.")

# --- ABA: Renda Per Capita ---
with tab_renda:
    st.subheader("Renda Per Capita vs. Desempenho (amostra)")
    st.markdown("Amostra aleatória para observar a concentração de desempenho em relação à renda per capita.")
    n_amostra = min(10_000, len(df_f))
    df_amostra = df_f.sample(n=n_amostra, random_state=42)
    fig_scatter = px.scatter(
        df_amostra, x="renda_per_capita", y="media_geral", opacity=0.4,
        color="media_geral", color_continuous_scale="Spectral",
        labels={"renda_per_capita": "Renda Per Capita Estimada (R$)", "media_geral": "Média Geral"},
    )
    st.plotly_chart(fig_scatter, width='stretch')
    st.caption(
        f"Amostra de {n_amostra:,} candidatos. ".replace(",", ".") +
        "Limitação: a faixa A (nenhuma renda) tem renda per capita estimada em 0."
    )

# --- ABA: Pública × Privada (grupo de controle) ---
with tab_escola:
    st.subheader("Escola Pública × Privada por Faixa de Renda")
    df_esc = df_f.dropna(subset=["tipo_escola"])
    if df_esc.empty:
        st.info("Nenhum registro com tipo de escola informado para os filtros atuais.")
    else:
        st.markdown(
            f"Apenas **{len(df_esc)/len(df_f)*100:.1f}%** dos candidatos do recorte informaram o tipo "
            "de escola (limitação conhecida da base). Usado como grupo de controle."
        )
        g = (
            df_esc.groupby(["Q006", "tipo_escola"], observed=True)["media_geral"]
            .mean().reset_index()
        )
        fig_escola = px.bar(
            g, x="Q006", y="media_geral", color="tipo_escola", barmode="group",
            category_orders={"Q006": ORDEM_RENDA},
            color_discrete_map={"Pública": "#DD8452", "Privada": "#55A868"},
            labels={"Q006": "Faixa de Renda", "media_geral": "Média Geral", "tipo_escola": "Tipo de escola"},
        )
        st.plotly_chart(fig_escola, width='stretch')
        st.caption(
            "Candidatos de escola privada superam os de escola pública em praticamente todas as "
            "faixas de renda — efeito próprio do tipo de escola mesmo controlando a renda."
        )

# --- ABA: Notas por Área ---
with tab_area:
    st.subheader("Desempenho por Área de Conhecimento e Faixa de Renda")
    st.markdown("Média de cada prova ao longo das faixas de renda — mostra quais áreas são mais sensíveis à renda.")
    g = df_f.groupby("Q006", observed=True)[COLS_NOTAS].mean().reset_index()
    g_long = g.melt(id_vars="Q006", var_name="Área", value_name="Nota média")
    g_long["Área"] = g_long["Área"].map(ROTULO_NOTAS)
    fig_area = px.line(
        g_long, x="Q006", y="Nota média", color="Área", markers=True,
        category_orders={"Q006": ORDEM_RENDA},
        labels={"Q006": "Faixa de Renda (A → Q)"},
    )
    st.plotly_chart(fig_area, width='stretch')
    st.caption("Todas as áreas crescem com a renda; Matemática é a mais sensível e Redação a menos.")
