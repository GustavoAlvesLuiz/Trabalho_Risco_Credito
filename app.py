import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import plotly.figure_factory as ff
import numpy as np
from sklearn.metrics import confusion_matrix, recall_score

st.set_page_config(page_title="Risco de Crédito", layout="wide", page_icon=":bank:")

@st.cache_data
def load_and_clean_data():
    try:
        d_frame = pd.read_csv('credit_risk_dataset - Base.csv')
    except FileNotFoundError:
        return None
    
    mediana_tempo = d_frame['tempo_emprego_anos'].median()
    d_frame.loc[d_frame['tempo_emprego_anos'] > 60, 'tempo_emprego_anos'] = mediana_tempo
    d_frame['tempo_emprego_anos'] = d_frame['tempo_emprego_anos'].fillna(0)
    
    mapa_inadimplencia = {'Y': 1, 'N': 0}
    if 'historico_inadimplencia' in d_frame.columns:
        d_frame['historico_inadimplencia_bin'] = d_frame['historico_inadimplencia'].map(mapa_inadimplencia)
    
    return d_frame

df = load_and_clean_data()

st.sidebar.header('Configurações', divider='blue')

if df is None:
    st.error("Arquivo 'credit_risk_dataset - Base.csv' não encontrado!")
    st.stop()

# --- Dados Tabulares ---
data_expander = st.sidebar.expander(label="# **Dados Tabulares**", icon=":material/table:")
with data_expander:
    with st.form("settings_form", clear_on_submit=False):
        explain_data = st.checkbox("Significado dos Dados")
        data_in_table = st.checkbox("Exibir Tabela de Dados")
        data_described = st.checkbox("Resumir Dados")
        settings_form_submitted = st.form_submit_button("Carregar")

# --- Calibragem da Heurística ---
heuristica_expander = st.sidebar.expander(label="# **Calibragem da Heurística**", icon=":material/tune:")
with heuristica_expander:
    st.markdown("**Pesos**")
    peso_renda = st.number_input("Peso: Renda Baixa", value=15, step=5)
    peso_emprego = st.number_input("Peso: Pouco Tempo", value=15, step=5)
    peso_divida = st.number_input("Peso: Dívida Alta", value=20, step=5)
    peso_historico = st.number_input("Peso: Histórico Sujo", value=50, step=5)
    
    st.markdown("---")
    st.markdown("**Cortes**")
    corte_renda = st.slider("Renda Mínima (R$)", 0, 100000, 60000)
    corte_emprego = st.slider("Tempo Emprego Mínimo (Anos)", 0, 10, 3)
    corte_divida = st.slider("Endividamento Máximo (%)", 0.1, 1.0, 0.30)
    
    st.markdown("---")
    corte_aprovacao = st.slider("🚫 Ponto de Corte", 0, 100, 35)

# --- Gráficos ---
graph_expander = st.sidebar.expander("# **Gráficos e Resultados**", icon=":material/monitoring:")
with graph_expander:
    with st.form("graphs_form", clear_on_submit=False):
        show_metrics = st.checkbox("Métricas (KPIs)")
        show_pie = st.checkbox("% de Aprovação")
        show_confusion = st.checkbox("Matriz de Confusão")
        show_score_dist = st.checkbox("Distribuição dos Scores")
        graphs_form_submitted = st.form_submit_button("Gerar")

# --- Lógica da Heurística ---
df['score_risco'] = 0
df.loc[df['renda_anual'] < corte_renda, 'score_risco'] += peso_renda
df.loc[df['tempo_emprego_anos'] < corte_emprego, 'score_risco'] += peso_emprego
df.loc[df['percentual_renda_comprometida'] > corte_divida, 'score_risco'] += peso_divida

if 'historico_inadimplencia_bin' in df.columns:
    df.loc[df['historico_inadimplencia_bin'] == 1, 'score_risco'] += peso_historico

df['decisao_modelo'] = np.where(df['score_risco'] >= corte_aprovacao, 1, 0)

# --- Página Principal ---
st.header('Projeto Risco de Crédito', divider='blue')

data_meaning = '''
- `renda_anual`: Renda anual
- `tempo_emprego_anos`: Tempo no emprego
- `percentual_renda_comprometida`: % da renda em dívidas
- `historico_inadimplencia`: Histórico sujo (Y/N)
- `score_risco`: Pontuação calculada
- `decisao_modelo`: 0 = Aprovado, 1 = Reprovado
'''

if settings_form_submitted:
    if explain_data:
        st.subheader("Dicionário", divider="gray")
        st.markdown(data_meaning)
    
    if data_in_table:
        st.subheader("Tabela de Dados", divider="gray")
        cols = ['renda_anual', 'tempo_emprego_anos', 'score_risco', 'decisao_modelo']
        st.dataframe(df[cols].head(50))
    
    if data_described:
        st.subheader("Resumo", divider="gray")
        st.write(df.describe())

if graphs_form_submitted:
    if show_metrics:
        st.subheader("Performance", divider="gray")
        total = len(df)
        aprovados = df[df['decisao_modelo'] == 0].shape[0]
        recall = recall_score(df['status_emprestimo'], df['decisao_modelo']) * 100
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Aprovação", f"{(aprovados/total)*100:.1f}%")
        c2.metric("Recall (Segurança)", f"{recall:.1f}%")
        c3.metric("Total", total)

    if show_pie:
        st.subheader("% Aprovação", divider="gray")
        frame = df['decisao_modelo'].value_counts().to_frame("count").reset_index()
        frame['decisao_modelo'] = frame['decisao_modelo'].map({0: 'Aprovado', 1: 'Reprovado'})
        plt.figure(figsize=(6, 6))
        plt.pie(frame['count'], labels=frame['decisao_modelo'], autopct='%1.1f%%', colors=['#66b3ff', '#ff9999'])
        st.pyplot(plt)

    if show_confusion:
        st.subheader("Matriz de Confusão", divider="gray")
        cm = confusion_matrix(df['status_emprestimo'], df['decisao_modelo'])
        plt.figure(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Aprovado', 'Reprovado'], yticklabels=['Bom', 'Mau'])
        st.pyplot(plt)

    if show_score_dist:
        st.subheader("Distribuição dos Scores", divider="gray")
        hist_data = [df['score_risco']]
        fig = ff.create_distplot(hist_data, ['Score'], bin_size=[5], colors=["#8A2BE2"])
        fig.add_vline(x=corte_aprovacao, line_dash="dash", line_color="red")
        st.plotly_chart(fig, use_container_width=True)