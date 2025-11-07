"""
Regression Models Module
=========================
Implements regression models for stock price prediction:
- Linear Regression
- Random Forest Regressor
- LSTM Neural Network

Author: AI Stock Prediction System
Date: 2025
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import joblib
import os
import logging
from typing import Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RegressionModels:
    """
    A class containing multiple regression models for stock price prediction.
    """
    
    def __init__(self, models_dir: str = "models", random_state: int = 42):
        """
        Initialize the RegressionModels class.
        
        Args:
            models_dir: Directory to save trained models
            random_state: Random seed for reproducibility
        """
        self.models_dir = models_dir
        self.random_state = random_state
        self.models = {}
        
        os.makedirs(models_dir, exist_ok=True)
        logger.info(f"Initialized RegressionModels with models_dir={models_dir}")
    
    def train_linear_regression(self, X_train: np.ndarray, y_train: np.ndarray,
                                X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """
        Train a Linear Regression model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            
        Returns:
            Dictionary containing model and metrics
        """
        logger.info("Training Linear Regression model...")
        
        # Initialize model
        model = LinearRegression()
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred, "Train")
        val_metrics = self._calculate_metrics(y_val, y_val_pred, "Validation")
        
        # Save model
        model_path = os.path.join(self.models_dir, 'linear_regression.pkl')
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Store model
        self.models['linear_regression'] = model
        
        return {
            'model': model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'model_path': model_path
        }
    
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           n_estimators: int = 100, max_depth: int = 10,
                           min_samples_split: int = 5) -> Dict:
        """
        Train a Random Forest Regressor model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            n_estimators: Number of trees
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split
            
        Returns:
            Dictionary containing model and metrics
        """
        logger.info("Training Random Forest Regressor...")
        
        # Flatten target if needed
        y_train = y_train.ravel()
        y_val = y_val.ravel()
        
        # Initialize model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=0
        )
        
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_val_pred = model.predict(X_val)
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred, "Train")
        val_metrics = self._calculate_metrics(y_val, y_val_pred, "Validation")
        
        # Get feature importance
        feature_importance = model.feature_importances_
        
        # Save model
        model_path = os.path.join(self.models_dir, 'random_forest_regressor.pkl')
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Store model
        self.models['random_forest'] = model
        
        return {
            'model': model,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'feature_importance': feature_importance,
            'model_path': model_path
        }
    
    def build_lstm_model(self, input_shape: Tuple, units: int = 64, 
                        dropout: float = 0.2) -> Sequential:
        """
        Build an LSTM model architecture.
        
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
            Dense(units=1)
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='mean_squared_error',
            metrics=['mae']
        )
        
        logger.info("LSTM model architecture built")
        logger.info(f"Model parameters: {model.count_params():,}")
        
        return model
    
    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray, y_val: np.ndarray,
                  units: int = 64, dropout: float = 0.2,
                  epochs: int = 50, batch_size: int = 32,
                  patience: int = 10) -> Dict:
        """
        Train an LSTM model for time series prediction.
        
        Args:
            X_train: Training sequences (samples, time_steps, features)
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            units: Number of LSTM units
            dropout: Dropout rate
            epochs: Number of training epochs
            batch_size: Batch size for training
            patience: Early stopping patience
            
        Returns:
            Dictionary containing model and metrics
        """
        logger.info("Training LSTM model...")
        logger.info(f"Input shape: {X_train.shape}")
        
        # Build model
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = self.build_lstm_model(input_shape, units, dropout)
        
        # Define callbacks
        model_path = os.path.join(self.models_dir, 'lstm_regressor.keras')
        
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
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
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
        y_train_pred = model.predict(X_train, verbose=0)
        y_val_pred = model.predict(X_val, verbose=0)
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_train_pred, "Train")
        val_metrics = self._calculate_metrics(y_val, y_val_pred, "Validation")
        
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
                          dataset_name: str = "") -> Dict:
        """
        Calculate regression metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            dataset_name: Name of dataset for logging
            
        Returns:
            Dictionary of metrics
        """
        # Ensure arrays are 1D
        y_true = y_true.flatten()
        y_pred = y_pred.flatten()
        
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
        
        if dataset_name:
            logger.info(f"\n{dataset_name} Metrics:")
            logger.info(f"  MAE:  {mae:.4f}")
            logger.info(f"  RMSE: {rmse:.4f}")
            logger.info(f"  R²:   {r2:.4f}")
            logger.info(f"  MAPE: {mape:.2f}%")
        
        return metrics
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, 
                      y_test: np.ndarray) -> Dict:
        """
        Evaluate a trained model on test data.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary containing predictions and metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available: {list(self.models.keys())}")
        
        model = self.models[model_name]
        
        # Make predictions
        if model_name == 'lstm':
            y_pred = model.predict(X_test, verbose=0)
        else:
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, f"Test ({model_name})")
        
        return {
            'predictions': y_pred,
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
                model_path = os.path.join(self.models_dir, 'lstm_regressor.keras')
            elif model_name == 'linear_regression':
                model_path = os.path.join(self.models_dir, 'linear_regression.pkl')
            elif model_name == 'random_forest':
                model_path = os.path.join(self.models_dir, 'random_forest_regressor.pkl')
        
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
                'MAE': metrics.get('MAE', np.nan),
                'RMSE': metrics.get('RMSE', np.nan),
                'R²': metrics.get('R2', np.nan),
                'MAPE': metrics.get('MAPE', np.nan)
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('RMSE')
        
        logger.info("\nModel Comparison:")
        logger.info(f"\n{df_comparison.to_string(index=False)}")
        
        return df_comparison


def main():
    """
    Demonstration of regression models.
    """
    from src.data_loader import StockDataLoader
    from src.feature_engineering import FeatureEngineer
    from src.preprocessing import DataPreprocessor
    
    # Load and prepare data
    loader = StockDataLoader(tickers=['AAPL'], start_date='2020-01-01')
    df = loader.fetch_stock_data('AAPL', save=False)
    
    engineer = FeatureEngineer(df)
    df_features = engineer.create_all_features(target_type='regression')
    
    feature_cols = engineer.get_feature_names(exclude=['Date', 'Target'])
    target_col = 'Target'
    
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.handle_missing_values(df_features)
    
    # For traditional ML models
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
        df_clean, feature_cols, target_col
    )
    X_train_sc, X_val_sc, X_test_sc = preprocessor.scale_features(X_train, X_val, X_test)
    y_train_sc, y_val_sc, y_test_sc = preprocessor.scale_target(y_train, y_val, y_test)
    
    # For LSTM
    lstm_data = preprocessor.prepare_data_for_lstm(
        df_clean, feature_cols, target_col, sequence_length=60
    )
    
    print("\n" + "="*50)
    print("TRAINING REGRESSION MODELS")
    print("="*50)
    
    # Initialize models
    reg_models = RegressionModels()
    results = {}
    
    # Train Linear Regression
    print("\n1. Linear Regression")
    print("-" * 50)
    lr_result = reg_models.train_linear_regression(X_train_sc, y_train_sc, X_val_sc, y_val_sc)
    results['Linear Regression'] = lr_result
    
    # Train Random Forest
    print("\n2. Random Forest")
    print("-" * 50)
    rf_result = reg_models.train_random_forest(X_train_sc, y_train_sc, X_val_sc, y_val_sc)
    results['Random Forest'] = rf_result
    
    # Train LSTM
    print("\n3. LSTM")
    print("-" * 50)
    lstm_result = reg_models.train_lstm(
        lstm_data['X_train'], lstm_data['y_train'],
        lstm_data['X_val'], lstm_data['y_val'],
        epochs=20
    )
    results['LSTM'] = lstm_result
    
    # Compare models
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    comparison_df = reg_models.compare_models(results)


if __name__ == "__main__":
    main()
