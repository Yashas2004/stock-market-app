"""
Evaluation Module
=================
Comprehensive model evaluation and comparison utilities.

Author: AI Stock Prediction System
Date: 2025
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Unified model evaluation class for regression and classification."""
    
    @staticmethod
    def evaluate_regression(y_true, y_pred, model_name="Model"):
        """Evaluate regression model performance."""
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        metrics = {
            'Model': model_name,
            'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'R2': r2_score(y_true, y_pred),
            'MAPE': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
        
        logger.info(f"\n{model_name} Regression Metrics:")
        for key, value in metrics.items():
            if key != 'Model':
                logger.info(f"  {key}: {value:.4f}")
        
        return metrics
    
    @staticmethod
    def evaluate_classification(y_true, y_pred, model_name="Model"):
        """Evaluate classification model performance."""
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred, zero_division=0),
            'Recall': recall_score(y_true, y_pred, zero_division=0),
            'F1': f1_score(y_true, y_pred, zero_division=0),
            'Confusion_Matrix': confusion_matrix(y_true, y_pred)
        }
        
        logger.info(f"\n{model_name} Classification Metrics:")
        for key, value in metrics.items():
            if key != 'Model' and key != 'Confusion_Matrix':
                logger.info(f"  {key}: {value:.4f}")
        
        return metrics
    
    @staticmethod
    def compare_regression_models(results_dict):
        """Compare multiple regression models."""
        comparison = []
        for name, metrics in results_dict.items():
            comparison.append({
                'Model': name,
                'MAE': metrics.get('MAE', np.nan),
                'RMSE': metrics.get('RMSE', np.nan),
                'R2': metrics.get('R2', np.nan)
            })
        
        df = pd.DataFrame(comparison).sort_values('RMSE')
        logger.info(f"\nRegression Models Comparison:\n{df.to_string(index=False)}")
        return df
    
    @staticmethod
    def compare_classification_models(results_dict):
        """Compare multiple classification models."""
        comparison = []
        for name, metrics in results_dict.items():
            comparison.append({
                'Model': name,
                'Accuracy': metrics.get('Accuracy', np.nan),
                'F1': metrics.get('F1', np.nan),
                'Precision': metrics.get('Precision', np.nan),
                'Recall': metrics.get('Recall', np.nan)
            })
        
        df = pd.DataFrame(comparison).sort_values('F1', ascending=False)
        logger.info(f"\nClassification Models Comparison:\n{df.to_string(index=False)}")
        return df
