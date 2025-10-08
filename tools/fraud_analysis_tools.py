import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

class FraudAnalysisTools:
    """Ferramentas específicas para análise de fraude em cartões de crédito"""
    
    def __init__(self):
        self.df = None
        self.scaler = StandardScaler()
        
    def load_data(self, df: pd.DataFrame):
        """Carrega dados para análise"""
        self.df = df.copy()
        return True
    
    def detect_fraud_patterns(self) -> dict:
        """Detecta padrões relacionados a fraude"""
        if self.df is None:
            return {"error": "Nenhum DataFrame carregado"}
        
        results = {}
        
        # Verificar se existe coluna de fraude (Class, Fraud, etc.)
        fraud_columns = ['Class', 'Fraud', 'is_fraud', 'fraud']
        fraud_col = None
        
        for col in fraud_columns:
            if col in self.df.columns:
                fraud_col = col
                break
        
        if fraud_col:
            results['fraud_distribution'] = dict(self.df[fraud_col].value_counts())
            results['fraud_percentage'] = (self.df[fraud_col].sum() / len(self.df)) * 100
            
            # Análise por valor (se existe coluna Amount)
            amount_columns = ['Amount', 'amount', 'valor', 'Valor']
            amount_col = None
            
            for col in amount_columns:
                if col in self.df.columns:
                    amount_col = col
                    break
            
            if amount_col:
                results['amount_analysis'] = {
                    'fraud_avg_amount': self.df[self.df[fraud_col] == 1][amount_col].mean(),
                    'normal_avg_amount': self.df[self.df[fraud_col] == 0][amount_col].mean(),
                    'fraud_median_amount': self.df[self.df[fraud_col] == 1][amount_col].median(),
                    'normal_median_amount': self.df[self.df[fraud_col] == 0][amount_col].median()
                }
            
            # Análise temporal (se existe coluna Time)
            time_columns = ['Time', 'time', 'tempo', 'Tempo']
            time_col = None
            
            for col in time_columns:
                if col in self.df.columns:
                    time_col = col
                    break
            
            if time_col:
                # Dividir em períodos (ex: horas do dia)
                self.df['hour'] = (self.df[time_col] / 3600) % 24
                fraud_by_hour = self.df.groupby('hour')[fraud_col].agg(['count', 'sum', 'mean'])
                results['temporal_analysis'] = fraud_by_hour.to_dict()
        
        else:
            results['message'] = "Coluna de fraude não encontrada. Realizando análise de anomalias."
            
            # Se não há coluna de fraude, usar detecção de anomalias
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                # Isolation Forest para detectar anomalias
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                anomalies = iso_forest.fit_predict(self.df[numeric_cols].fillna(0))
                results['anomaly_detection'] = {
                    'total_anomalies': int(np.sum(anomalies == -1)),
                    'anomaly_percentage': float(np.sum(anomalies == -1) / len(anomalies) * 100)
                }
        
        return results
    
    def analyze_transaction_patterns(self) -> dict:
        """Analisa padrões de transação"""
        if self.df is None:
            return {"error": "Nenhum DataFrame carregado"}
        
        patterns = {}
        
        # Análise de valores
        amount_columns = ['Amount', 'amount', 'valor', 'Valor']
        amount_col = None
        
        for col in amount_columns:
            if col in self.df.columns:
                amount_col = col
                break
        
        if amount_col:
            patterns['amount_stats'] = {
                'min': float(self.df[amount_col].min()),
                'max': float(self.df[amount_col].max()),
                'mean': float(self.df[amount_col].mean()),
                'median': float(self.df[amount_col].median()),
                'std': float(self.df[amount_col].std())
            }
            
            # Categorizar transações por valor
            patterns['amount_categories'] = {
                'micro': int(np.sum(self.df[amount_col] < 10)),
                'small': int(np.sum((self.df[amount_col] >= 10) & (self.df[amount_col] < 100))),
                'medium': int(np.sum((self.df[amount_col] >= 100) & (self.df[amount_col] < 1000))),
                'large': int(np.sum(self.df[amount_col] >= 1000))
            }
        
        # Análise de frequência por características do cartão
        card_columns = ['V1', 'V2', 'V3', 'V4', 'V5']  # Características típicas de PCA
        if any(col in self.df.columns for col in card_columns):
            available_features = [col for col in card_columns if col in self.df.columns]
            patterns['feature_analysis'] = {}
            
            for feature in available_features:
                patterns['feature_analysis'][feature] = {
                    'mean': float(self.df[feature].mean()),
                    'std': float(self.df[feature].std()),
                    'range': float(self.df[feature].max() - self.df[feature].min())
                }
        
        return patterns
    
    def create_fraud_visualizations(self) -> list:
        """Cria visualizações específicas para análise de fraude"""
        if self.df is None:
            return ["error: Nenhum DataFrame carregado"]
        
        visualizations = []
        
        # Verificar coluna de fraude
        fraud_columns = ['Class', 'Fraud', 'is_fraud', 'fraud']
        fraud_col = None
        
        for col in fraud_columns:
            if col in self.df.columns:
                fraud_col = col
                break
        
        # Verificar coluna de valor
        amount_columns = ['Amount', 'amount', 'valor', 'Valor']
        amount_col = None
        
        for col in amount_columns:
            if col in self.df.columns:
                amount_col = col
                break
        
        if fraud_col and amount_col:
            # 1. Distribuição de valores por classe (fraud vs normal)
            plt.figure(figsize=(12, 6))
            
            plt.subplot(1, 2, 1)
            fraud_amounts = self.df[self.df[fraud_col] == 1][amount_col]
            normal_amounts = self.df[self.df[fraud_col] == 0][amount_col]
            
            plt.hist(normal_amounts, bins=50, alpha=0.7, label='Normal', color='green')
            plt.hist(fraud_amounts, bins=50, alpha=0.7, label='Fraude', color='red')
            plt.xlabel('Valor da Transação')
            plt.ylabel('Frequência')
            plt.title('Distribuição de Valores: Normal vs Fraude')
            plt.legend()
            plt.yscale('log')
            
            # 2. Box plot de valores por classe
            plt.subplot(1, 2, 2)
            fraud_data = [normal_amounts, fraud_amounts]
            plt.boxplot(fraud_data, labels=['Normal', 'Fraude'])
            plt.ylabel('Valor da Transação')
            plt.title('Box Plot: Valores por Classe')
            
            plt.tight_layout()
            
            # Salvar visualização
            import io
            import base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            visualizations.append({
                'title': 'Análise de Valores: Normal vs Fraude',
                'image': img_base64,
                'description': 'Comparação da distribuição de valores entre transações normais e fraudulentas'
            })
            
            # 3. Análise temporal (se disponível)
            time_columns = ['Time', 'time', 'tempo', 'Tempo']
            time_col = None
            
            for col in time_columns:
                if col in self.df.columns:
                    time_col = col
                    break
            
            if time_col:
                plt.figure(figsize=(12, 6))
                
                # Converter tempo para horas
                hours = (self.df[time_col] / 3600) % 24
                
                plt.subplot(1, 2, 1)
                fraud_hours = hours[self.df[fraud_col] == 1]
                normal_hours = hours[self.df[fraud_col] == 0]
                
                plt.hist(normal_hours, bins=24, alpha=0.7, label='Normal', color='green', density=True)
                plt.hist(fraud_hours, bins=24, alpha=0.7, label='Fraude', color='red', density=True)
                plt.xlabel('Hora do Dia')
                plt.ylabel('Densidade')
                plt.title('Distribuição Temporal: Normal vs Fraude')
                plt.legend()
                
                # Taxa de fraude por hora
                plt.subplot(1, 2, 2)
                df_temp = self.df.copy()
                df_temp['hour'] = hours.astype(int)
                hourly_fraud = df_temp.groupby('hour')[fraud_col].agg(['count', 'sum'])
                hourly_fraud['rate'] = hourly_fraud['sum'] / hourly_fraud['count'] * 100
                
                plt.bar(hourly_fraud.index, hourly_fraud['rate'], color='orange', alpha=0.7)
                plt.xlabel('Hora do Dia')
                plt.ylabel('Taxa de Fraude (%)')
                plt.title('Taxa de Fraude por Hora')
                
                plt.tight_layout()
                
                buffer = io.BytesIO()
                plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
                buffer.seek(0)
                img_base64 = base64.b64encode(buffer.getvalue()).decode()
                plt.close()
                
                visualizations.append({
                    'title': 'Análise Temporal de Fraudes',
                    'image': img_base64,
                    'description': 'Padrões temporais de fraudes ao longo do dia'
                })
        
        # 4. Análise de correlação entre features (se disponível)
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 5:
            plt.figure(figsize=(10, 8))
            
            # Selecionar algumas features para correlação
            features_to_plot = list(numeric_cols[:10])  # Primeiras 10 features numéricas
            corr_matrix = self.df[features_to_plot].corr()
            
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                       square=True, fmt='.2f')
            plt.title('Matriz de Correlação entre Features')
            plt.tight_layout()
            
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            visualizations.append({
                'title': 'Matriz de Correlação entre Features',
                'image': img_base64,
                'description': 'Correlações entre as principais features do dataset'
            })
        
        return visualizations
    
    def generate_fraud_insights(self) -> list:
        """Gera insights específicos sobre fraude"""
        if self.df is None:
            return ["Erro: Nenhum DataFrame carregado"]
        
        insights = []
        
        # Detectar padrões de fraude
        fraud_patterns = self.detect_fraud_patterns()
        
        if 'fraud_percentage' in fraud_patterns:
            fraud_rate = fraud_patterns['fraud_percentage']
            insights.append(f"Taxa de fraude no dataset: {fraud_rate:.3f}%")
            
            if fraud_rate < 1:
                insights.append("Dataset altamente desbalanceado - considere técnicas de balanceamento")
            elif fraud_rate > 10:
                insights.append("Taxa de fraude elevada - necessária investigação urgente")
        
        if 'amount_analysis' in fraud_patterns:
            amount_info = fraud_patterns['amount_analysis']
            fraud_avg = amount_info.get('fraud_avg_amount', 0)
            normal_avg = amount_info.get('normal_avg_amount', 0)
            
            if fraud_avg > normal_avg:
                insights.append(f"Transações fraudulentas têm valor médio superior (${fraud_avg:.2f} vs ${normal_avg:.2f})")
            else:
                insights.append(f"Transações fraudulentas têm valor médio inferior (${fraud_avg:.2f} vs ${normal_avg:.2f})")
        
        if 'anomaly_detection' in fraud_patterns:
            anomaly_rate = fraud_patterns['anomaly_detection']['anomaly_percentage']
            insights.append(f"Detectadas {anomaly_rate:.2f}% de transações anômalas usando Isolation Forest")
        
        # Análise de padrões de transação
        transaction_patterns = self.analyze_transaction_patterns()
        
        if 'amount_categories' in transaction_patterns:
            categories = transaction_patterns['amount_categories']
            total = sum(categories.values())
            
            for category, count in categories.items():
                percentage = (count / total) * 100
                insights.append(f"Transações {category}: {count:,} ({percentage:.1f}%)")
        
        # Insights sobre features (se disponível)
        if 'feature_analysis' in transaction_patterns:
            feature_info = transaction_patterns['feature_analysis']
            high_variance_features = []
            
            for feature, stats in feature_info.items():
                if stats['std'] > 2 * abs(stats['mean']):  # Alta variabilidade
                    high_variance_features.append(feature)
            
            if high_variance_features:
                insights.append(f"Features com alta variabilidade: {', '.join(high_variance_features)}")
        
        return insights
    
    def recommend_actions(self) -> list:
        """Recomenda ações baseadas na análise"""
        if self.df is None:
            return ["Erro: Nenhum DataFrame carregado"]
        
        recommendations = []
        
        # Verificar se há coluna de fraude
        fraud_columns = ['Class', 'Fraud', 'is_fraud', 'fraud']
        has_fraud_column = any(col in self.df.columns for col in fraud_columns)
        
        if has_fraud_column:
            fraud_patterns = self.detect_fraud_patterns()
            
            if fraud_patterns.get('fraud_percentage', 0) < 1:
                recommendations.extend([
                    "🎯 Aplicar técnicas de oversampling (SMOTE) para balancear o dataset",
                    "📊 Usar métricas apropriadas para dados desbalanceados (Precision, Recall, F1)",
                    "🔍 Considerar algoritmos especializados em detecção de anomalias"
                ])
            
            if 'amount_analysis' in fraud_patterns:
                recommendations.extend([
                    "💰 Implementar regras baseadas em valor das transações",
                    "📈 Monitorar padrões de gastos dos usuários",
                    "⚠️ Criar alertas para transações com valores atípicos"
                ])
            
            if 'temporal_analysis' in fraud_patterns:
                recommendations.extend([
                    "⏰ Implementar monitoramento temporal em tempo real",
                    "🌙 Dar atenção especial a transações em horários incomuns",
                    "📅 Analisar padrões sazonais e de final de semana"
                ])
        
        else:
            recommendations.extend([
                "🔍 Implementar sistema de detecção de anomalias não supervisionado",
                "📊 Coletar dados de feedback para criar labels de fraude",
                "🤖 Usar clustering para identificar grupos suspeitos"
            ])
        
        # Recomendações gerais
        recommendations.extend([
            "🛡️ Implementar sistema de monitoramento contínuo",
            "🔐 Desenvolver sistema de scoring de risco em tempo real",
            "📱 Criar alertas automáticos para transações suspeitas",
            "🎓 Treinar equipe para identificar padrões de fraude",
            "📋 Documentar todos os casos de fraude para análise futura"
        ])
        
        return recommendations