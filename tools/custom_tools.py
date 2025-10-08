import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import io
import base64
from typing import Dict, List, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

class CSVAnalyzer:
    """Classe para análise automática de arquivos CSV"""
    
    def __init__(self):
        self.df = None
        self.analysis_results = {}
        
    def load_csv(self, file_path: str) -> Dict[str, Any]:
        """Carrega arquivo CSV e faz análise inicial"""
        try:
            # Verificar se arquivo existe
            import os
            if not os.path.exists(file_path):
                return {"error": f"Arquivo não encontrado: {file_path}"}
            
            # Verificar se é um arquivo
            if not os.path.isfile(file_path):
                return {"error": f"Caminho não é um arquivo: {file_path}"}
            
            # Verificar tamanho do arquivo
            file_size = os.path.getsize(file_path)
            if file_size == 0:
                return {"error": "Arquivo está vazio"}
            
            print(f"🔍 Carregando arquivo: {file_path}")
            print(f"📊 Tamanho do arquivo: {file_size:,} bytes")
            
            # Tenta diferentes encodings e separadores
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
            separators = [';', ',', '\t', '|']  # Priorizar ponto e vírgula
            
            for encoding in encodings:
                for separator in separators:
                    try:
                        print(f"🔄 Tentando encoding: {encoding} com separador: '{separator}'")
                        
                        # Para arquivos muito grandes, carrega uma amostra primeiro
                        if file_size > 50_000_000:  # > 50MB
                            print("📂 Arquivo grande detectado, carregando amostra...")
                            self.df = pd.read_csv(file_path, encoding=encoding, sep=separator, nrows=50000)
                        else:
                            self.df = pd.read_csv(file_path, encoding=encoding, sep=separator)
                        
                        # Verificar se o carregamento foi bem-sucedido (mais de 1 coluna ou dados válidos)
                        if self.df.shape[1] > 1:
                            # Limpar nomes das colunas
                            self.df.columns = [str(col).strip().replace('"', '') for col in self.df.columns]
                            
                            print(f"✅ Sucesso com encoding: {encoding} e separador: '{separator}'")
                            print(f"✅ Arquivo carregado: {self.df.shape[0]:,} linhas x {self.df.shape[1]} colunas")
                            print(f"✅ Colunas encontradas: {list(self.df.columns)}")
                            
                            break  # Sair do loop de separadores
                        
                    except Exception as e:
                        continue
                
                # Se encontrou um formato válido, sair do loop de encodings
                if self.df is not None and self.df.shape[1] > 1:
                    break
            
            if self.df is None:
                return {"error": "Não foi possível ler o arquivo com nenhum encoding testado"}
            
            # Análise básica
            info = {
                "shape": self.df.shape,
                "columns": list(self.df.columns),
                "dtypes": dict(self.df.dtypes.astype(str)),
                "missing_values": dict(self.df.isnull().sum()),
                "memory_usage": self.df.memory_usage(deep=True).sum(),
                "sample_data": self.df.head().to_dict('records')[:3],
                "file_size_bytes": file_size
            }
            
            print(f"✅ Arquivo carregado: {info['shape'][0]:,} linhas x {info['shape'][1]} colunas")
            return info
            
        except FileNotFoundError:
            return {"error": f"Arquivo não encontrado: {file_path}"}
        except PermissionError:
            return {"error": f"Sem permissão para ler o arquivo: {file_path}"}
        except Exception as e:
            return {"error": f"Erro ao carregar CSV: {str(e)}"}
    
    def analyze_data_types(self) -> Dict[str, Any]:
        """Analisa os tipos de dados e sugere categorizações"""
        if self.df is None:
            return {"error": "Nenhum DataFrame carregado"}
        
        analysis = {
            "numeric_columns": [],
            "categorical_columns": [],
            "datetime_columns": [],
            "text_columns": [],
            "recommendations": []
        }
        
        for col in self.df.columns:
            dtype = str(self.df[col].dtype)
            unique_count = self.df[col].nunique()
            total_count = len(self.df)
            
            # Detectar colunas numéricas
            if dtype in ['int64', 'float64', 'int32', 'float32']:
                analysis["numeric_columns"].append({
                    "name": col,
                    "dtype": dtype,
                    "min": self.df[col].min(),
                    "max": self.df[col].max(),
                    "mean": self.df[col].mean() if pd.api.types.is_numeric_dtype(self.df[col]) else None,
                    "unique_count": unique_count
                })
            
            # Detectar colunas categóricas
            elif unique_count / total_count < 0.1 and unique_count > 1:
                analysis["categorical_columns"].append({
                    "name": col,
                    "unique_count": unique_count,
                    "top_values": dict(self.df[col].value_counts().head())
                })
            
            # Detectar possíveis datas
            elif 'date' in col.lower() or 'time' in col.lower():
                analysis["datetime_columns"].append(col)
            
            # Colunas de texto
            else:
                analysis["text_columns"].append({
                    "name": col,
                    "unique_count": unique_count,
                    "avg_length": self.df[col].astype(str).str.len().mean()
                })
        
        return analysis
    
    def generate_statistical_summary(self) -> Dict[str, Any]:
        """Gera resumo estatístico dos dados"""
        if self.df is None:
            return {"error": "Nenhum DataFrame carregado"}
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        summary = {
            "basic_stats": self.df.describe().to_dict(),
            "correlation_matrix": {},
            "outliers": {},
            "missing_data_analysis": {}
        }
        
        # Matriz de correlação
        if len(numeric_cols) > 1:
            corr_matrix = self.df[numeric_cols].corr()
            summary["correlation_matrix"] = corr_matrix.to_dict()
        
        # Análise de outliers (usando IQR)
        for col in numeric_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            summary["outliers"][col] = {
                "count": len(outliers),
                "percentage": len(outliers) / len(self.df) * 100
            }
        
        # Análise de dados faltantes
        missing_data = self.df.isnull().sum()
        summary["missing_data_analysis"] = {
            "total_missing": int(missing_data.sum()),
            "missing_by_column": dict(missing_data[missing_data > 0])
        }
        
        return summary
    
    def suggest_visualizations(self) -> List[Dict[str, Any]]:
        """Sugere visualizações baseadas nos tipos de dados"""
        if self.df is None:
            return [{"error": "Nenhum DataFrame carregado"}]
        
        suggestions = []
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
        
        # Sugestões para colunas numéricas
        if len(numeric_cols) > 0:
            suggestions.append({
                "type": "histogram",
                "title": "Distribuição das Variáveis Numéricas",
                "columns": list(numeric_cols[:4]),  # Limita a 4 colunas
                "description": "Histogramas mostram a distribuição dos valores"
            })
            
        if len(numeric_cols) >= 2:
            suggestions.append({
                "type": "correlation_heatmap",
                "title": "Matriz de Correlação",
                "columns": list(numeric_cols),
                "description": "Heatmap mostra correlações entre variáveis numéricas"
            })
            
            suggestions.append({
                "type": "scatter_plot",
                "title": "Gráfico de Dispersão",
                "columns": list(numeric_cols[:2]),
                "description": "Relação entre duas variáveis numéricas"
            })
        
        # Sugestões para colunas categóricas
        if len(categorical_cols) > 0:
            for col in categorical_cols[:2]:  # Limita a 2 colunas categóricas
                if self.df[col].nunique() <= 20:  # Evita muitas categorias
                    suggestions.append({
                        "type": "bar_chart",
                        "title": f"Distribuição de {col}",
                        "columns": [col],
                        "description": f"Contagem de valores únicos em {col}"
                    })
        
        # Sugestões para combinações
        if len(numeric_cols) > 0 and len(categorical_cols) > 0:
            suggestions.append({
                "type": "box_plot",
                "title": "Box Plot por Categoria",
                "columns": [list(numeric_cols)[0], list(categorical_cols)[0]],
                "description": "Distribuição de variável numérica por categoria"
            })
        
        return suggestions
    
    def create_visualization(self, viz_type: str, columns: List[str], title: str = "") -> str:
        """Cria visualização e retorna como string base64"""
        if self.df is None:
            return "error: Nenhum DataFrame carregado"
        
        plt.figure(figsize=(12, 8))
        sns.set_style("whitegrid")
        
        # Filtrar colunas que realmente existem no DataFrame
        existing_columns = [col for col in columns if col in self.df.columns]
        if not existing_columns:
            return "error: Nenhuma das colunas especificadas existe no DataFrame"
        
        try:
            if viz_type == "histogram":
                if len(columns) == 1:
                    plt.hist(self.df[columns[0]].dropna(), bins=30, alpha=0.7)
                    plt.xlabel(columns[0])
                    plt.ylabel('Frequência')
                else:
                    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
                    axes = axes.ravel()
                    for i, col in enumerate(columns[:4]):
                        if i < len(axes):
                            axes[i].hist(self.df[col].dropna(), bins=30, alpha=0.7)
                            axes[i].set_title(col)
                            axes[i].set_ylabel('Frequência')
            
            elif viz_type == "correlation_heatmap":
                numeric_df = self.df[columns].select_dtypes(include=[np.number])
                corr_matrix = numeric_df.corr()
                sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
            
            elif viz_type == "scatter_plot":
                if len(columns) >= 2:
                    plt.scatter(self.df[columns[0]], self.df[columns[1]], alpha=0.6)
                    plt.xlabel(columns[0])
                    plt.ylabel(columns[1])
            
            elif viz_type == "bar_chart":
                value_counts = self.df[columns[0]].value_counts()
                plt.bar(range(len(value_counts)), value_counts.values)
                plt.xticks(range(len(value_counts)), value_counts.index, rotation=45)
                plt.ylabel('Contagem')
            
            elif viz_type == "box_plot":
                if len(columns) >= 2:
                    self.df.boxplot(column=columns[0], by=columns[1])
                    plt.xticks(rotation=45)
            
            plt.title(title)
            plt.tight_layout()
            
            # Converter para base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return img_base64
            
        except Exception as e:
            plt.close()
            return f"error: {str(e)}"
    
    def generate_insights(self) -> List[str]:
        """Gera insights automáticos baseados na análise dos dados"""
        if self.df is None:
            return ["Erro: Nenhum DataFrame carregado"]
        
        insights = []
        
        # Insights sobre tamanho dos dados
        rows, cols = self.df.shape
        insights.append(f"Dataset contém {rows:,} registros e {cols} colunas")
        
        # Insights sobre dados faltantes
        missing_data = self.df.isnull().sum().sum()
        if missing_data > 0:
            missing_percentage = (missing_data / (rows * cols)) * 100
            insights.append(f"Encontrados {missing_data:,} valores faltantes ({missing_percentage:.1f}% do total)")
        
        # Insights sobre tipos de dados
        numeric_cols = len(self.df.select_dtypes(include=[np.number]).columns)
        categorical_cols = len(self.df.select_dtypes(include=['object', 'category']).columns)
        
        insights.append(f"Dataset possui {numeric_cols} colunas numéricas e {categorical_cols} colunas categóricas")
        
        # Insights sobre duplicatas
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            insights.append(f"Encontradas {duplicates:,} linhas duplicadas ({duplicates/rows*100:.1f}%)")
        
        # Insights sobre correlações (se existirem colunas numéricas suficientes)
        numeric_df = self.df.select_dtypes(include=[np.number])
        if len(numeric_df.columns) >= 2:
            corr_matrix = numeric_df.corr()
            # Encontra correlações altas (ignorando diagonal)
            high_corr = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.7:
                        col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                        high_corr.append(f"{col1} e {col2} ({corr_val:.2f})")
            
            if high_corr:
                insights.append(f"Correlações altas encontradas: {', '.join(high_corr[:3])}")
        
        return insights