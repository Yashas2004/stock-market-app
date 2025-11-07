"""
Classification Models Module
=============================
Implements classification models for stock trend prediction (Up/Down):
- Logistic Regression
- XGBoost Classifier
- LSTM Binary Classifier

Author: AI Stock Prediction System
Date: 2025
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, classification_report, roc_auc_score)
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
import os
import logging
from typing import Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClassificationModels:
    """
    A class containing multiple classification models for stock trend prediction.
    """
    
    def __init__(self, models_dir: str = "models", random_state: int = 42):
        """
        Initialize the ClassificationModels class.
        
        Args:
            models_dir: Directory to save trained models
            random_state: Random seed for reproducibility
        """
        self.models_dir = models_dir
        self.random_state = random_state
        self.models = {}
        
        os.makedirs(models_dir, exist_ok=True)
        logger.info(f"Initialized ClassificationModels with models_dir={models_dir}")
    
    def train_logistic_regression(self, X_train: np.ndarray, y_train: np.ndarray,
                                  X_val: np.ndarray, y_val: np.ndarray,
                                  max_iter: int = 1000) -> Dict:
        """
        Train a Logistic Regression classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            max_iter: Maximum iterations
            
        Returns:
            Dictionary containing model and metrics
        """
        logger.info("Training Logistic Regression classifier...")
        
        # Flatten labels if needed
        y_train = y_train.ravel()
        y_val = y_val.ravel()
        
        # Initialize model
        model = LogisticRegression(
            max_iter=max_iter,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Probability predictions
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_val_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(
            y_train, y_train_pred, y_train_proba, "Train"
        )
        val_metrics = self._calculate_metrics(
            y_val, y_val_pred, y_val_proba, "Validation"
        )
        
        # Save model
        model_path = os.path.join(self.models_dir, 'logistic_regression_clf.pkl')
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Store model
        self.models['logistic_regression'] = model
        
        return {
            'model': model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'model_path': model_path
        }
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: np.ndarray, y_val: np.ndarray,
                     n_estimators: int = 100, max_depth: int = 6,
                     learning_rate: float = 0.1) -> Dict:
        """
        Train an XGBoost classifier.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            
        Returns:
            Dictionary containing model and metrics
        """
        logger.info("Training XGBoost classifier...")
        
        # Flatten labels if needed
        y_train = y_train.ravel()
        y_val = y_val.ravel()
        
        # Initialize model
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=self.random_state,
            eval_metric='logloss',
            use_label_encoder=False,
            n_jobs=-1
        )
        
        # Train model with early stopping
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Probability predictions
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_val_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(
            y_train, y_train_pred, y_train_proba, "Train"
        )
        val_metrics = self._calculate_metrics(
            y_val, y_val_pred, y_val_proba, "Validation"
        )
        
        # Get feature importance
        feature_importance = model.feature_importances_
        
        # Save model
        model_path = os.path.join(self.models_dir, 'xgboost_classifier.pkl')
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Store model
        self.models['xgboost'] = model
        
        return {
            'model': model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'feature_importance': feature_importance,
            'model_path': model_path
        }
    
    def build_lstm_classifier(self, input_shape: Tuple, units: int = 50,
                             dropout: float = 0.2) -> Sequential:
        """
        Build an LSTM binary classifier architecture.
        
        Args:
            input_shape: Shape of input data (time_steps, features)
            units: Number of LSTM units
            dropout: Dropout rate
            
        Returns:
            Compiled LSTM model
        """
        model = Sequential([
            LSTM(units=units, return_sequences=True, input_shape=input_shape),
            Dropout(dropout),
            LSTM(units=units//2, return_sequences=False),
            Dropout(dropout),
            Dense(units=32, activation='relu'),
            Dense(units=1, activation='sigmoid')
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        logger.info("LSTM classifier architecture built")
        logger.info(f"Model parameters: {model.count_params():,}")
        
        return model
    
    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray, y_val: np.ndarray,
                  units: int = 50, dropout: float = 0.2,
                  epochs: int = 50, batch_size: int = 32,
                  patience: int = 10) -> Dict:
        """
        Train an LSTM binary classifier for trend prediction.
        
        Args:
            X_train: Training sequences (samples, time_steps, features)
            y_train: Training labels
            X_val: Validation sequences
            y_val: Validation labels
            units: Number of LSTM units
            dropout: Dropout rate
            epochs: Number of training epochs
            batch_size: Batch size
            patience: Early stopping patience
            
        Returns:
            Dictionary containing model and metrics
        """
        logger.info("Training LSTM classifier...")
        logger.info(f"Input shape: {X_train.shape}")
        
        # Build model
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = self.build_lstm_classifier(input_shape, units, dropout)
        
        # Define callbacks
        model_path = os.path.join(self.models_dir, 'lstm_classifier.keras')
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=0
            )
        ]
        
        # Train model
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Make predictions
        y_train_proba = model.predict(X_train, verbose=0).flatten()
        y_val_proba = model.predict(X_val, verbose=0).flatten()
        
        y_train_pred = (y_train_proba > 0.5).astype(int)
        y_val_pred = (y_val_proba > 0.5).astype(int)
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(
            y_train.flatten(), y_train_pred, y_train_proba, "Train"
        )
        val_metrics = self._calculate_metrics(
            y_val.flatten(), y_val_pred, y_val_proba, "Validation"
        )
        
        logger.info(f"Model saved to {model_path}")
        
        # Store model
        self.models['lstm'] = model
        
        return {
            'model': model,
            'history': history.history,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'model_path': model_path
        }
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                          y_proba: Optional[np.ndarray] = None,
                          dataset_name: str = "") -> Dict:
        """
        Calculate classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities
            dataset_name: Name of dataset for logging
            
        Returns:
            Dictionary of metrics
        """
        # Ensure arrays are 1D
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        conf_matrix = confusion_matrix(y_true, y_pred)
        
        metrics = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'Confusion Matrix': conf_matrix
        }
        
        # Add ROC-AUC if probabilities are provided
        if y_proba is not None:
            try:
                roc_auc = roc_auc_score(y_true, y_proba)
                metrics['ROC-AUC'] = roc_auc
            except:
                metrics['ROC-AUC'] = None
        
        if dataset_name:
            logger.info(f"\n{dataset_name} Metrics:")
            logger.info(f"  Accuracy:  {accuracy:.4f}")
            logger.info(f"  Precision: {precision:.4f}")
            logger.info(f"  Recall:    {recall:.4f}")
            logger.info(f"  F1 Score:  {f1:.4f}")
            if 'ROC-AUC' in metrics and metrics['ROC-AUC'] is not None:
                logger.info(f"  ROC-AUC:   {metrics['ROC-AUC']:.4f}")
            logger.info(f"\nConfusion Matrix:\n{conf_matrix}")
        
        return metrics
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray,
                      y_test: np.ndarray) -> Dict:
        """
        Evaluate a trained model on test data.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary containing predictions and metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available: {list(self.models.keys())}")
        
        model = self.models[model_name]
        
        # Make predictions
        if model_name == 'lstm':
            y_proba = model.predict(X_test, verbose=0).flatten()
            y_pred = (y_proba > 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = self._calculate_metrics(
            y_test.flatten(), y_pred, y_proba, f"Test ({model_name})"
        )
        
        return {
            'predictions': y_pred,
            'probabilities': y_proba,
            'metrics': metrics
        }
    
    def load_model(self, model_name: str, model_path: Optional[str] = None):
        """
        Load a previously saved model.
        
        Args:
            model_name: Name to store the model under
            model_path: Path to the saved model file
        """
        if model_path is None:
            if model_name == 'lstm':
                model_path = os.path.join(self.models_dir, 'lstm_classifier.keras')
            elif model_name == 'logistic_regression':
                model_path = os.path.join(self.models_dir, 'logistic_regression_clf.pkl')
            elif model_name == 'xgboost':
                model_path = os.path.join(self.models_dir, 'xgboost_classifier.pkl')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if model_name == 'lstm':
            model = keras.models.load_model(model_path)
        else:
            model = joblib.load(model_path)
        
        self.models[model_name] = model
        logger.info(f"Loaded model '{model_name}' from {model_path}")
        
        return model
    
    def compare_models(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare metrics across different models.
        
        Args:
            results: Dictionary of model results
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_data = []
        
        for model_name, result in results.items():
            metrics = result.get('val_metrics', result.get('metrics', {}))
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics.get('Accuracy', np.nan),
                'Precision': metrics.get('Precision', np.nan),
                'Recall': metrics.get('Recall', np.nan),
                'F1': metrics.get('F1', np.nan),
                'ROC-AUC': metrics.get('ROC-AUC', np.nan)
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('F1', ascending=False)
        
        logger.info("\nModel Comparison:")
        logger.info(f"\n{df_comparison.to_string(index=False)}")
        
        return df_comparison
    
    def get_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 target_names: Optional[list] = None) -> str:
        """
        Generate a detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Names of the target classes
            
        Returns:
            Classification report as string
        """
        if target_names is None:
            target_names = ['Down (0)', 'Up (1)']
        
        report = classification_report(y_true, y_pred, target_names=target_names)
        return report


def main():
    """
    Demonstration of classification models.
    """
    from src.data_loader import StockDataLoader
    from src.feature_engineering import FeatureEngineer
    from src.preprocessing import DataPreprocessor
    
    # Load and prepare data
    loader = StockDataLoader(tickers=['AAPL'], start_date='2020-01-01')
    df = loader.fetch_stock_data('AAPL', save=False)
    
    engineer = FeatureEngineer(df)
    df_features = engineer.create_all_features(target_type='classification')
    
    feature_cols = engineer.get_feature_names(exclude=['Date', 'Target'])
    target_col = 'Target'
    
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.handle_missing_values(df_features)
    
    # For traditional ML models
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
        df_clean, feature_cols, target_col
    )
    X_train_sc, X_val_sc, X_test_sc = preprocessor.scale_features(X_train, X_val, X_test)
    
    # For LSTM (don't scale labels for classification)
    lstm_data = preprocessor.prepare_data_for_lstm(
        df_clean, feature_cols, target_col, sequence_length=60
    )
    
    # But we need original labels for classification
    y_train_cls = y_train.astype(int)
    y_val_cls = y_val.astype(int)
    
    print("\n" + "="*50)
    print("TRAINING CLASSIFICATION MODELS")
    print("="*50)
    
    # Initialize models
    clf_models = ClassificationModels()
    results = {}
    
    # Train Logistic Regression
    print("\n1. Logistic Regression")
    print("-" * 50)
    lr_result = clf_models.train_logistic_regression(X_train_sc, y_train_cls, X_val_sc, y_val_cls)
    results['Logistic Regression'] = lr_result
    
    # Train XGBoost
    print("\n2. XGBoost")
    print("-" * 50)
    xgb_result = clf_models.train_xgboost(X_train_sc, y_train_cls, X_val_sc, y_val_cls)
    results['XGBoost'] = xgb_result
    
    # Train LSTM
    print("\n3. LSTM Classifier")
    print("-" * 50)
    # Convert LSTM targets to binary (they're already in the data)
    lstm_result = clf_models.train_lstm(
        lstm_data['X_train'], lstm_data['y_train'].astype(int),
        lstm_data['X_val'], lstm_data['y_val'].astype(int),
        epochs=20
    )
    results['LSTM'] = lstm_result
    
    # Compare models
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    comparison_df = clf_models.compare_models(results)


if __name__ == "__main__":
    main()
