import streamlit as st
import pandas as pd
import numpy as np
from langchain.agents.agent_types import AgentType
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_groq import ChatGroq
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import os
import sys
import io
import base64
import matplotlib.pyplot as plt
import seaborn as sns
from tools.custom_tools import CSVAnalyzer

# Configurar encoding UTF-8 para evitar problemas com caracteres especiais
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Configurar o ambiente para UTF-8
os.environ['PYTHONIOENCODING'] = 'utf-8'

# Configurar matplotlib para uso sem GUI
import matplotlib
matplotlib.use('Agg')
plt.style.use('default')
sns.set_palette("husl")

# Carregar variáveis de ambiente
load_dotenv()

def get_api_key():
    """Função para obter a chave da API de diferentes fontes"""
    # Tentar primeiro dos secrets do Streamlit
    try:
        if "GROQ_API_KEY" in st.secrets:
            api_key = st.secrets["GROQ_API_KEY"]
            os.environ["GROQ_API_KEY"] = api_key  # Definir também como variável de ambiente
            return api_key
    except:
        pass
    
    # Tentar das variáveis de ambiente (para desenvolvimento local)
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return api_key
    
    return None

def main():
    st.set_page_config(page_title="Agente de Análise de CSV", layout="wide")
    st.title("🤖 Agente de Análise de CSV")
    st.write("Faça upload de um arquivo CSV e faça perguntas sobre seus dados.")

    # Inicializar o estado da sessão para o histórico de chat
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "df" not in st.session_state:
        st.session_state.df = None
    if "analyzer" not in st.session_state:
        st.session_state.analyzer = CSVAnalyzer()
    if "analysis_complete" not in st.session_state:
        st.session_state.analysis_complete = False

    # Sidebar para upload de arquivo e configuração
    with st.sidebar:
        st.header("Configurações")
        
        # Buscar chave da API Groq dos secrets ou .env
        groq_api_key = get_api_key()
        
        if groq_api_key:
            # Determinar a origem da chave
            if "GROQ_API_KEY" in st.secrets:
                st.success("✅ Chave API carregada dos Secrets do Streamlit")
            else:
                st.success("✅ Chave API carregada do arquivo .env (desenvolvimento local)")
        else:
            st.error("❌ Chave API não encontrada")
            st.info("💡 Para deploy: Configure GROQ_API_KEY nos Secrets do Streamlit")
            st.info("💡 Para desenvolvimento local: Certifique-se de que o arquivo .env contém: GROQ_API_KEY='sua_chave'")
        
        uploaded_file = st.file_uploader("Selecione um arquivo CSV", type="csv")

        if uploaded_file is not None and groq_api_key:
            # Usar hash do arquivo + nome para detectar mudanças mais precisamente
            import hashlib
            file_content = uploaded_file.getvalue()
            file_hash = hashlib.md5(file_content).hexdigest()[:8]  # Primeiros 8 caracteres
            file_identifier = f"{uploaded_file.name}_{file_hash}"
            
            stored_identifier = st.session_state.get('current_file_id', None)
            
            # Se o identificador mudou, resetar TUDO
            if stored_identifier != file_identifier:
                st.warning(f"🔄 NOVO ARQUIVO DETECTADO: {uploaded_file.name}")
                if stored_identifier:
                    st.info(f"📂 Arquivo anterior: {stored_identifier}")
                
                # LIMPEZA FORÇADA - remover TODOS os estados relacionados
                all_keys = list(st.session_state.keys())
                keys_to_keep = ['current_file_id']  # Manter apenas o ID do arquivo atual
                
                for key in all_keys:
                    if key not in keys_to_keep:
                        del st.session_state[key]
                
                # Definir novo identificador PRIMEIRO
                st.session_state.current_file_id = file_identifier
                
                # Reinicializar estados essenciais
                st.session_state.chat_history = []
                st.session_state.analyzer = CSVAnalyzer()
                st.session_state.analysis_complete = False
                
                st.success(f"✅ RESET COMPLETO - Novo arquivo: {uploaded_file.name}")
                
                # Forçar rerun para garantir que o estado seja limpo
                st.rerun()
            
            try:
                # Salvar arquivo temporariamente para usar com CSVAnalyzer
                temp_file_path = f"temp_{uploaded_file.name}"
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Usar CSVAnalyzer para carregar e analisar
                with st.spinner("🔍 Analisando arquivo CSV..."):
                    load_result = st.session_state.analyzer.load_csv(temp_file_path)
                    
                if 'error' in load_result:
                    st.error(f"Erro ao carregar arquivo: {load_result['error']}")
                    # Limpar arquivo temporário mesmo em caso de erro
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                    return
                
                # Definir DataFrame
                st.session_state.df = st.session_state.analyzer.df
                df = st.session_state.df
                
                # Limpar arquivo temporário
                os.remove(temp_file_path)
                
                # Inicializar o agente
                llm = ChatGroq(
                    model="gemma2-9b-it", 
                    temperature=0
                )
                
                st.session_state.agent = create_pandas_dataframe_agent(
                    llm,
                    df,
                    verbose=True,
                    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,  # Compatível com Gemma2
                    allow_dangerous_code=True,  # Permitir a execução de código
                    prefix="""
Você é um assistente especializado em análise de dados em português do Brasil. 
Responda sempre em português do Brasil de forma clara e objetiva.
Use encoding UTF-8 para todos os textos.
Quando analisar dados, seja específico e forneça insights úteis.
Sempre explique seus cálculos e raciocínios.
"""
                )
                st.success("✅ Arquivo CSV carregado e agente inicializado com sucesso!")
                st.session_state.analysis_complete = True
                
                # SEMPRE atualizar as informações do arquivo (forçar sobrescrita)
                st.session_state.file_info = {
                    'name': uploaded_file.name,
                    'shape': load_result['shape'],
                    'file_size_bytes': load_result['file_size_bytes'],
                    'columns': list(df.columns),
                    'dtypes': dict(df.dtypes.astype(str))
                }
                
                # Gerar insights automáticos
                try:
                    insights = st.session_state.analyzer.generate_insights()
                    with st.expander("🔍 Insights Automáticos"):
                        for insight in insights:
                            st.write(f"• {insight}")
                except Exception as e:
                    st.warning(f"Não foi possível gerar insights automáticos: {str(e)}")
                
            except Exception as e:
                st.error(f"Erro ao carregar o arquivo ou inicializar o agente: {e}")
        elif not groq_api_key:
            st.warning("⚠️ Chave da API Groq não encontrada")
            st.info("💡 Para deploy: Configure GROQ_API_KEY nos Secrets do Streamlit")
            st.info("💡 Para desenvolvimento local: Verifique se o arquivo .env contém: GROQ_API_KEY='sua_chave'")


    # Seção de Análises Automáticas
    if st.session_state.df is not None and st.session_state.analysis_complete:
        # Tabs para organizar conteúdo
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Dados", "📈 Visualizações", "🔍 Análises", "💬 Chat"])
        
        with tab1:
            st.subheader("📋 Pré-visualização do DataFrame")
            st.dataframe(st.session_state.df.head())
            
            # Análise de tipos de dados
            st.subheader("🔍 Análise de Tipos de Dados")
            data_types_analysis = st.session_state.analyzer.analyze_data_types()
            
            col1, col2 = st.columns(2)
            with col1:
                if data_types_analysis.get("numeric_columns"):
                    st.write("**Colunas Numéricas:**")
                    for col_info in data_types_analysis["numeric_columns"]:
                        st.write(f"• {col_info['name']} ({col_info['dtype']})")
                
                if data_types_analysis.get("categorical_columns"):
                    st.write("**Colunas Categóricas:**")
                    for col_info in data_types_analysis["categorical_columns"]:
                        st.write(f"• {col_info['name']} ({col_info['unique_count']} valores únicos)")
            
            with col2:
                if data_types_analysis.get("text_columns"):
                    st.write("**Colunas de Texto:**")
                    for col_info in data_types_analysis["text_columns"]:
                        st.write(f"• {col_info['name']} ({col_info['unique_count']} valores únicos)")
                
                if data_types_analysis.get("datetime_columns"):
                    st.write("**Colunas de Data/Hora:**")
                    for col in data_types_analysis["datetime_columns"]:
                        st.write(f"• {col}")
        
        with tab2:
            st.subheader("📈 Visualizações Automáticas")
            
            if st.session_state.df is not None:
                df = st.session_state.df
                
                # Detectar tipos de colunas
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
                
                st.write(f"**Colunas numéricas encontradas:** {len(numeric_cols)}")
                st.write(f"**Colunas categóricas encontradas:** {len(categorical_cols)}")
                
                if len(numeric_cols) == 0 and len(categorical_cols) == 0:
                    st.warning("Não foram encontradas colunas adequadas para visualização. Verifique se o arquivo foi carregado corretamente.")
                else:
                    # Layout em colunas
                    col1, col2 = st.columns(2)
                    
                    # Histogramas para variáveis numéricas
                    if len(numeric_cols) > 0:
                        with col1:
                            st.write("### 📊 Distribuições Numéricas")
                            for col in numeric_cols[:3]:  # Máximo 3 gráficos
                                try:
                                    if df[col].notna().sum() > 0:  # Verificar se tem dados válidos
                                        fig, ax = plt.subplots(figsize=(8, 6))
                                        df[col].dropna().hist(bins=min(30, df[col].nunique()), ax=ax, alpha=0.7, color='skyblue')
                                        ax.set_title(f'Distribuição: {col}')
                                        ax.set_xlabel(col)
                                        ax.set_ylabel('Frequência')
                                        st.pyplot(fig)
                                        plt.close()
                                except Exception as e:
                                    st.error(f"Erro ao gerar gráfico para {col}: {str(e)}")
                    
                    # Gráficos para variáveis categóricas
                    if len(categorical_cols) > 0:
                        with col2:
                            st.write("### 📈 Distribuições Categóricas")
                            for col in categorical_cols[:3]:  # Máximo 3 gráficos
                                try:
                                    unique_values = df[col].nunique()
                                    if unique_values <= 20 and unique_values > 1:  # Só exibir se reasonable
                                        fig, ax = plt.subplots(figsize=(8, 6))
                                        value_counts = df[col].value_counts().head(10)
                                        value_counts.plot(kind='bar', ax=ax, color='lightcoral')
                                        ax.set_title(f'Top 10: {col}')
                                        ax.set_xlabel(col)
                                        ax.set_ylabel('Contagem')
                                        plt.xticks(rotation=45, ha='right')
                                        plt.tight_layout()
                                        st.pyplot(fig)
                                        plt.close()
                                    elif unique_values > 20:
                                        st.info(f"'{col}': {unique_values} valores únicos (muitos para visualizar)")
                                except Exception as e:
                                    st.error(f"Erro ao gerar gráfico para {col}: {str(e)}")
                    
                    # Matriz de correlação se houver múltiplas variáveis numéricas
                    if len(numeric_cols) > 1:
                        st.write("### 🔥 Matriz de Correlação")
                        try:
                            fig, ax = plt.subplots(figsize=(10, 8))
                            correlation_matrix = df[numeric_cols].corr()
                            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
                            ax.set_title('Correlação entre Variáveis Numéricas')
                            st.pyplot(fig)
                            plt.close()
                        except Exception as e:
                            st.error(f"Erro ao gerar matriz de correlação: {str(e)}")
            else:
                st.info("👆 Faça upload de um arquivo CSV para ver as visualizações!")
        
        with tab3:
            st.subheader("📊 Resumo Estatístico")
            
            # Análise estatística
            statistical_summary = st.session_state.analyzer.generate_statistical_summary()
            
            if not statistical_summary.get('error'):
                # Estatísticas básicas
                if statistical_summary.get('basic_stats'):
                    st.write("**Estatísticas Descritivas:**")
                    stats_df = pd.DataFrame(statistical_summary['basic_stats'])
                    st.dataframe(stats_df)
                
                # Matriz de correlação
                if statistical_summary.get('correlation_matrix'):
                    st.write("**Correlações mais fortes:**")
                    corr_df = pd.DataFrame(statistical_summary['correlation_matrix'])
                    
                    # Encontrar correlações altas
                    high_correlations = []
                    for col1 in corr_df.columns:
                        for col2 in corr_df.columns:
                            if col1 != col2:
                                corr_value = corr_df.loc[col1, col2]
                                if abs(corr_value) > 0.5:
                                    high_correlations.append((col1, col2, corr_value))
                    
                    if high_correlations:
                        for col1, col2, corr in high_correlations[:5]:
                            st.write(f"• {col1} ↔ {col2}: {corr:.3f}")
                    else:
                        st.write("Nenhuma correlação forte encontrada.")
                
                # Análise de outliers
                if statistical_summary.get('outliers'):
                    st.write("**Análise de Outliers:**")
                    for col, outlier_info in statistical_summary['outliers'].items():
                        if outlier_info['count'] > 0:
                            st.write(f"• {col}: {outlier_info['count']} outliers ({outlier_info['percentage']:.1f}%)")
                
                # Dados faltantes
                if statistical_summary.get('missing_data_analysis'):
                    missing_info = statistical_summary['missing_data_analysis']
                    if missing_info['total_missing'] > 0:
                        st.write("**Dados Faltantes:**")
                        st.write(f"Total: {missing_info['total_missing']:,} valores")
                        for col, missing_count in missing_info['missing_by_column'].items():
                            percentage = (missing_count / len(st.session_state.df)) * 100
                            st.write(f"• {col}: {missing_count:,} ({percentage:.1f}%)")
            else:
                st.error(f"Erro na análise estatística: {statistical_summary['error']}")
        
        with tab4:
            # Conteúdo do chat (código original)
            render_chat_interface()
    
    elif st.session_state.df is not None:
        st.subheader("Pré-visualização do DataFrame")
        st.dataframe(st.session_state.df.head())
        render_chat_interface()
    else:
        st.info("👆 Faça upload de um arquivo CSV para começar a análise automática!")

def render_chat_interface():
    """Renderiza a interface de chat"""

    # Exibir histórico do chat
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input do usuário
    if prompt := st.chat_input("Faça uma pergunta sobre o CSV..."):
        if st.session_state.agent is not None:
            # Adicionar mensagem do usuário ao histórico
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Obter resposta do agente
            with st.spinner("Analisando e pensando..."):
                try:
                    response = st.session_state.agent.invoke(prompt)
                    
                    # A resposta do agente pode estar em um dicionário com a chave 'output'
                    if isinstance(response, dict):
                        if "output" in response:
                            answer = response["output"]
                        elif "result" in response:
                            answer = response["result"]  
                        else:
                            # Se não tem 'output' nem 'result', pegar o primeiro valor
                            answer = str(list(response.values())[0]) if response else "Resposta vazia"
                    else:
                        answer = str(response) if response else "Resposta vazia"
                    
                    # Garantir que a resposta não está vazia
                    if not answer or answer.strip() == "":
                        answer = "Desculpe, não consegui gerar uma resposta. Tente reformular sua pergunta."
                    
                    # Garantir que a resposta está em UTF-8
                    if isinstance(answer, bytes):
                        answer = answer.decode('utf-8', errors='replace')
                    
                    # Limpar caracteres problemáticos se necessário
                    answer = answer.encode('utf-8', errors='replace').decode('utf-8')
                        
                    # Adicionar resposta do agente ao histórico
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    with st.chat_message("assistant"):
                        st.markdown(answer)
                except Exception as e:
                    error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
                    st.error(f"Ocorreu um erro ao processar sua pergunta: {error_msg}")
        else:
            st.warning("Por favor, carregue um arquivo CSV e insira a chave da API na barra lateral para começar.")

if __name__ == "__main__":
    main()
