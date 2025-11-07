"""
Preprocessing Module
====================
Handles data preprocessing including scaling, splitting, and sequence creation for LSTM.

Author: AI Stock Prediction System
Date: 2025
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional
import joblib
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    A class to preprocess stock market data for machine learning models.
    """
    
    def __init__(self, scaler_type: str = 'minmax'):
        """
        Initialize the DataPreprocessor.
        
        Args:
            scaler_type: Type of scaler ('minmax' or 'standard')
        """
        self.scaler_type = scaler_type
        self.feature_scaler = None
        self.target_scaler = None
        
        if scaler_type == 'minmax':
            self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
            self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        elif scaler_type == 'standard':
            self.feature_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
        else:
            raise ValueError("scaler_type must be 'minmax' or 'standard'")
        
        logger.info(f"Initialized DataPreprocessor with {scaler_type} scaler")
    
    def handle_missing_values(self, df: pd.DataFrame, method: str = 'ffill') -> pd.DataFrame:
        """
        Handle missing values in the dataframe.
        
        Args:
            df: Input DataFrame
            method: Method to handle missing values ('ffill', 'bfill', 'drop', 'interpolate')
            
        Returns:
            DataFrame with handled missing values
        """
        initial_nulls = df.isnull().sum().sum()
        
        if initial_nulls == 0:
            logger.info("No missing values found")
            return df
        
        logger.info(f"Found {initial_nulls} missing values")
        
        if method == 'ffill':
            df = df.fillna(method='ffill')
        elif method == 'bfill':
            df = df.fillna(method='bfill')
        elif method == 'drop':
            df = df.dropna()
        elif method == 'interpolate':
            df = df.interpolate(method='linear')
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Fill any remaining NaN with 0
        df = df.fillna(0)
        
        final_nulls = df.isnull().sum().sum()
        logger.info(f"Missing values after handling: {final_nulls}")
        
        return df
    
    def remove_outliers(self, df: pd.DataFrame, columns: List[str], 
                       method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
        """
        Remove outliers from specified columns.
        
        Args:
            df: Input DataFrame
            columns: List of columns to check for outliers
            method: Method for outlier detection ('iqr' or 'zscore')
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outliers removed
        """
        initial_rows = len(df)
        df_clean = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
            
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df_clean = df_clean[z_scores < threshold]
        
        final_rows = len(df_clean)
        removed = initial_rows - final_rows
        
        if removed > 0:
            logger.info(f"Removed {removed} outlier rows ({removed/initial_rows*100:.2f}%)")
        
        return df_clean
    
    def split_data(self, df: pd.DataFrame, feature_columns: List[str], 
                   target_column: str, test_size: float = 0.15, 
                   val_size: float = 0.15, shuffle: bool = False,
                   random_state: int = 42) -> Tuple:
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: Input DataFrame
            feature_columns: List of feature column names
            target_column: Name of target column
            test_size: Proportion of data for testing
            val_size: Proportion of data for validation
            shuffle: Whether to shuffle data before splitting
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        X = df[feature_columns].values
        y = df[target_column].values.reshape(-1, 1)
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=shuffle, random_state=random_state
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            shuffle=shuffle, random_state=random_state
        )
        
        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train: np.ndarray, X_val: np.ndarray, 
                      X_test: np.ndarray) -> Tuple:
        """
        Scale features using the fitted scaler.
        
        Args:
            X_train: Training features
            X_val: Validation features
            X_test: Test features
            
        Returns:
            Tuple of scaled (X_train, X_val, X_test)
        """
        # Fit on training data only
        X_train_scaled = self.feature_scaler.fit_transform(X_train)
        
        # Transform validation and test data
        X_val_scaled = self.feature_scaler.transform(X_val)
        X_test_scaled = self.feature_scaler.transform(X_test)
        
        logger.info("Features scaled successfully")
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def scale_target(self, y_train: np.ndarray, y_val: np.ndarray, 
                    y_test: np.ndarray) -> Tuple:
        """
        Scale target variable using the fitted scaler.
        
        Args:
            y_train: Training targets
            y_val: Validation targets
            y_test: Test targets
            
        Returns:
            Tuple of scaled (y_train, y_val, y_test)
        """
        # Fit on training data only
        y_train_scaled = self.target_scaler.fit_transform(y_train)
        
        # Transform validation and test data
        y_val_scaled = self.target_scaler.transform(y_val)
        y_test_scaled = self.target_scaler.transform(y_test)
        
        logger.info("Target variable scaled successfully")
        
        return y_train_scaled, y_val_scaled, y_test_scaled
    
    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """
        Inverse transform the scaled target back to original scale.
        
        Args:
            y_scaled: Scaled target values
            
        Returns:
            Original scale target values
        """
        return self.target_scaler.inverse_transform(y_scaled)
    
    def create_sequences(self, X: np.ndarray, y: np.ndarray, 
                        sequence_length: int = 60) -> Tuple:
        """
        Create sequences for LSTM models.
        
        Args:
            X: Feature array
            y: Target array
            sequence_length: Number of time steps in each sequence
            
        Returns:
            Tuple of (X_sequences, y_sequences)
        """
        X_sequences = []
        y_sequences = []
        
        for i in range(sequence_length, len(X)):
            X_sequences.append(X[i-sequence_length:i])
            y_sequences.append(y[i])
        
        X_sequences = np.array(X_sequences)
        y_sequences = np.array(y_sequences)
        
        logger.info(f"Created sequences - Shape: {X_sequences.shape}")
        
        return X_sequences, y_sequences
    
    def prepare_data_for_lstm(self, df: pd.DataFrame, feature_columns: List[str],
                             target_column: str, sequence_length: int = 60,
                             test_size: float = 0.15, val_size: float = 0.15) -> dict:
        """
        Prepare data specifically for LSTM models.
        
        Args:
            df: Input DataFrame
            feature_columns: List of feature column names
            target_column: Name of target column
            sequence_length: Number of time steps for LSTM
            test_size: Proportion for test set
            val_size: Proportion for validation set
            
        Returns:
            Dictionary containing all prepared data
        """
        logger.info("Preparing data for LSTM...")
        
        # Extract features and target
        X = df[feature_columns].values
        y = df[target_column].values.reshape(-1, 1)
        
        # Scale the data
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y)
        
        # Calculate split indices
        total_samples = len(X_scaled)
        test_samples = int(total_samples * test_size)
        val_samples = int(total_samples * val_size)
        train_samples = total_samples - test_samples - val_samples
        
        # Split data chronologically (no shuffle for time series)
        X_train = X_scaled[:train_samples]
        y_train = y_scaled[:train_samples]
        
        X_val = X_scaled[train_samples:train_samples + val_samples]
        y_val = y_scaled[train_samples:train_samples + val_samples]
        
        X_test = X_scaled[train_samples + val_samples:]
        y_test = y_scaled[train_samples + val_samples:]
        
        # Create sequences
        X_train_seq, y_train_seq = self.create_sequences(X_train, y_train, sequence_length)
        X_val_seq, y_val_seq = self.create_sequences(X_val, y_val, sequence_length)
        X_test_seq, y_test_seq = self.create_sequences(X_test, y_test, sequence_length)
        
        logger.info(f"LSTM data preparation complete")
        logger.info(f"Train sequences: {X_train_seq.shape}")
        logger.info(f"Val sequences: {X_val_seq.shape}")
        logger.info(f"Test sequences: {X_test_seq.shape}")
        
        return {
            'X_train': X_train_seq,
            'X_val': X_val_seq,
            'X_test': X_test_seq,
            'y_train': y_train_seq,
            'y_val': y_val_seq,
            'y_test': y_test_seq
        }
    
    def save_scalers(self, filepath_prefix: str = "models/scaler"):
        """
        Save fitted scalers to disk.
        
        Args:
            filepath_prefix: Prefix for scaler filenames
        """
        os.makedirs(os.path.dirname(filepath_prefix), exist_ok=True)
        
        feature_scaler_path = f"{filepath_prefix}_features.pkl"
        target_scaler_path = f"{filepath_prefix}_target.pkl"
        
        joblib.dump(self.feature_scaler, feature_scaler_path)
        joblib.dump(self.target_scaler, target_scaler_path)
        
        logger.info(f"Scalers saved to {filepath_prefix}_*.pkl")
    
    def load_scalers(self, filepath_prefix: str = "models/scaler"):
        """
        Load previously saved scalers.
        
        Args:
            filepath_prefix: Prefix for scaler filenames
        """
        feature_scaler_path = f"{filepath_prefix}_features.pkl"
        target_scaler_path = f"{filepath_prefix}_target.pkl"
        
        self.feature_scaler = joblib.load(feature_scaler_path)
        self.target_scaler = joblib.load(target_scaler_path)
        
        logger.info(f"Scalers loaded from {filepath_prefix}_*.pkl")


def main():
    """
    Demonstration of data preprocessing.
    """
    from src.data_loader import StockDataLoader
    from src.feature_engineering import FeatureEngineer
    
    # Load data
    loader = StockDataLoader(tickers=['AAPL'], start_date='2020-01-01')
    df = loader.fetch_stock_data('AAPL', save=False)
    
    # Engineer features
    engineer = FeatureEngineer(df)
    df_features = engineer.create_all_features(target_type='regression')
    
    # Get feature and target columns
    feature_cols = engineer.get_feature_names(exclude=['Date', 'Target'])
    target_col = 'Target'
    
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(scaler_type='minmax')
    
    # Handle missing values
    df_clean = preprocessor.handle_missing_values(df_features)
    print(f"\nClean data shape: {df_clean.shape}")
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
        df_clean, feature_cols, target_col
    )
    
    # Scale data
    X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.scale_features(
        X_train, X_val, X_test
    )
    y_train_scaled, y_val_scaled, y_test_scaled = preprocessor.scale_target(
        y_train, y_val, y_test
    )
    
    print(f"\nScaled training data shape: {X_train_scaled.shape}")
    print(f"Feature range after scaling: [{X_train_scaled.min():.3f}, {X_train_scaled.max():.3f}]")
    
    # Prepare LSTM data
    lstm_data = preprocessor.prepare_data_for_lstm(
        df_clean, feature_cols, target_col, sequence_length=60
    )
    
    print(f"\nLSTM sequence shape: {lstm_data['X_train'].shape}")
    print(f"  (samples, time_steps, features)")


if __name__ == "__main__":
    main()
