"""
Visualization Module
====================
Create interactive and static visualizations for stock predictions.

Author: AI Stock Prediction System
Date: 2025
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (14, 7)


class StockVisualizer:
    """Visualization utilities for stock prediction analysis."""
    
    @staticmethod
    def plot_actual_vs_predicted(y_true, y_pred, dates=None, title="Actual vs Predicted"):
        """Plot actual vs predicted prices with matplotlib."""
        plt.figure(figsize=(14, 7))
        
        if dates is not None:
            plt.plot(dates, y_true, label='Actual', color='blue', linewidth=2)
            plt.plot(dates, y_pred, label='Predicted', color='red', linewidth=2, alpha=0.7)
            plt.xlabel('Date')
        else:
            plt.plot(y_true, label='Actual', color='blue', linewidth=2)
            plt.plot(y_pred, label='Predicted', color='red', linewidth=2, alpha=0.7)
            plt.xlabel('Time Steps')
        
        plt.ylabel('Price')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_interactive_predictions(df, title="Stock Price Predictions"):
        """Create interactive plotly chart."""
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['Actual'],
            mode='lines', name='Actual Price',
            line=dict(color='blue', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=df.index, y=df['Predicted'],
            mode='lines', name='Predicted Price',
            line=dict(color='red', width=2)
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Price ($)',
            hovermode='x unified',
            template='plotly_dark'
        )
        
        return fig
    
    @staticmethod
    def plot_feature_importance(feature_names, importance_values, top_n=20):
        """Plot feature importance."""
        # Sort features by importance
        indices = np.argsort(importance_values)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importance = importance_values[indices]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_importance, color='skyblue')
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_confusion_matrix(cm, title="Confusion Matrix"):
        """Plot confusion matrix."""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Down', 'Up'],
                   yticklabels=['Down', 'Up'])
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_training_history(history, title="Training History"):
        """Plot training and validation loss/metrics."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(history['loss'], label='Train Loss')
        axes[0].plot(history['val_loss'], label='Val Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Metrics (MAE or Accuracy)
        metric_key = 'mae' if 'mae' in history else 'accuracy'
        val_metric_key = f'val_{metric_key}'
        
        axes[1].plot(history[metric_key], label=f'Train {metric_key.upper()}')
        axes[1].plot(history[val_metric_key], label=f'Val {metric_key.upper()}')
        axes[1].set_title(f'Model {metric_key.upper()}')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel(metric_key.upper())
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_stock_with_indicators(df, ticker="Stock"):
        """Plot stock price with technical indicators."""
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(f'{ticker} Price & Moving Averages', 'RSI', 'Volume'),
            row_heights=[0.5, 0.25, 0.25]
        )
        
        # Price and Moving Averages
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Close', line=dict(color='blue')), row=1, col=1)
        if 'MA_7' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['MA_7'], name='MA7', line=dict(color='orange')), row=1, col=1)
        if 'MA_21' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['MA_21'], name='MA21', line=dict(color='green')), row=1, col=1)
        
        # RSI
        if 'RSI_14' in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df['RSI_14'], name='RSI', line=dict(color='purple')), row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        # Volume
        fig.add_trace(go.Bar(x=df.index, y=df['Volume'], name='Volume', marker=dict(color='lightblue')), row=3, col=1)
        
        fig.update_layout(height=800, title_text=f"{ticker} Technical Analysis", template='plotly_dark')
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="RSI", row=2, col=1)
        fig.update_yaxes(title_text="Volume", row=3, col=1)
        
        return fig
