"""
Feature Engineering Module
===========================
This module creates technical indicators and features for stock prediction.
Includes: Moving Averages, RSI, Volatility, Returns, and more.

Author: AI Stock Prediction System
Date: 2025
"""

import pandas as pd
import numpy as np
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    A class to engineer features from stock market data.
    Implements various technical indicators and transformations.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the FeatureEngineer.
        
        Args:
            df: DataFrame with stock data containing OHLCV columns
        """
        self.df = df.copy()
        logger.info(f"Initialized FeatureEngineer with {len(df)} rows")
    
    def add_moving_averages(self, windows: List[int] = [7, 21, 50]) -> pd.DataFrame:
        """
        Add Simple Moving Averages (SMA) for specified windows.
        
        Args:
            windows: List of window sizes for moving averages
            
        Returns:
            DataFrame with added MA columns
        """
        for window in windows:
            col_name = f'MA_{window}'
            self.df[col_name] = self.df['Close'].rolling(window=window).mean()
            logger.info(f"Added {col_name}")
        
        return self.df
    
    def add_exponential_moving_averages(self, spans: List[int] = [12, 26]) -> pd.DataFrame:
        """
        Add Exponential Moving Averages (EMA) for specified spans.
        
        Args:
            spans: List of span values for EMA
            
        Returns:
            DataFrame with added EMA columns
        """
        for span in spans:
            col_name = f'EMA_{span}'
            self.df[col_name] = self.df['Close'].ewm(span=span, adjust=False).mean()
            logger.info(f"Added {col_name}")
        
        return self.df
    
    def add_rsi(self, period: int = 14) -> pd.DataFrame:
        """
        Add Relative Strength Index (RSI).
        
        RSI = 100 - (100 / (1 + RS))
        where RS = Average Gain / Average Loss
        
        Args:
            period: RSI period (typically 14)
            
        Returns:
            DataFrame with added RSI column
        """
        # Calculate price changes
        delta = self.df['Close'].diff()
        
        # Separate gains and losses
        gain = delta.clip(lower=0).rolling(window=period).mean()
        loss = (-delta).clip(lower=0).rolling(window=period).mean()
        
        # Calculate RS and RSI
        rs = gain / loss
        self.df[f'RSI_{period}'] = 100 - (100 / (1 + rs))
        
        logger.info(f"Added RSI_{period}")
        return self.df
    
    def add_macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """
        Add MACD (Moving Average Convergence Divergence) indicator.
        
        Args:
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
            
        Returns:
            DataFrame with MACD columns
        """
        # Calculate MACD line
        ema_fast = self.df['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = self.df['Close'].ewm(span=slow, adjust=False).mean()
        self.df['MACD'] = ema_fast - ema_slow
        
        # Calculate signal line
        self.df['MACD_Signal'] = self.df['MACD'].ewm(span=signal, adjust=False).mean()
        
        # Calculate MACD histogram
        self.df['MACD_Hist'] = self.df['MACD'] - self.df['MACD_Signal']
        
        logger.info("Added MACD indicators")
        return self.df
    
    def add_bollinger_bands(self, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        """
        Add Bollinger Bands.
        
        Args:
            window: Rolling window size
            num_std: Number of standard deviations
            
        Returns:
            DataFrame with Bollinger Band columns
        """
        # Calculate middle band (SMA)
        self.df['BB_Middle'] = self.df['Close'].rolling(window=window).mean()
        
        # Calculate standard deviation
        rolling_std = self.df['Close'].rolling(window=window).std()
        
        # Calculate upper and lower bands
        self.df['BB_Upper'] = self.df['BB_Middle'] + (rolling_std * num_std)
        self.df['BB_Lower'] = self.df['BB_Middle'] - (rolling_std * num_std)
        
        # Calculate bandwidth
        self.df['BB_Width'] = self.df['BB_Upper'] - self.df['BB_Lower']
        
        logger.info("Added Bollinger Bands")
        return self.df
    
    def add_returns(self) -> pd.DataFrame:
        """
        Add daily return percentage.
        
        Returns:
            DataFrame with return columns
        """
        # Daily returns
        self.df['Daily_Return'] = self.df['Close'].pct_change() * 100
        
        # Log returns
        self.df['Log_Return'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
        
        logger.info("Added return features")
        return self.df
    
    def add_volatility(self, window: int = 20) -> pd.DataFrame:
        """
        Add volatility indicators.
        
        Args:
            window: Rolling window for volatility calculation
            
        Returns:
            DataFrame with volatility columns
        """
        # Historical volatility (standard deviation of returns)
        self.df['Volatility'] = self.df['Daily_Return'].rolling(window=window).std()
        
        # Average True Range (ATR)
        high_low = self.df['High'] - self.df['Low']
        high_close = np.abs(self.df['High'] - self.df['Close'].shift())
        low_close = np.abs(self.df['Low'] - self.df['Close'].shift())
        
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        self.df['ATR'] = true_range.rolling(window).mean()
        
        logger.info(f"Added volatility indicators with window={window}")
        return self.df
    
    def add_volume_features(self) -> pd.DataFrame:
        """
        Add volume-based features.
        
        Returns:
            DataFrame with volume features
        """
        # Volume moving average
        self.df['Volume_MA_20'] = self.df['Volume'].rolling(window=20).mean()
        
        # Volume ratio
        self.df['Volume_Ratio'] = self.df['Volume'] / self.df['Volume_MA_20']
        
        # On-Balance Volume (OBV)
        price_diff = self.df['Close'].diff()
        obv_series = (np.sign(price_diff) * self.df['Volume'])
        self.df['OBV'] = obv_series.fillna(0).cumsum()
        
        logger.info("Added volume features")
        return self.df
    
    def add_price_momentum(self, periods: List[int] = [1, 5, 10]) -> pd.DataFrame:
        """
        Add price momentum features.
        
        Args:
            periods: List of periods for momentum calculation
            
        Returns:
            DataFrame with momentum features
        """
        for period in periods:
            col_name = f'Momentum_{period}'
            self.df[col_name] = self.df['Close'].diff(period)
            logger.info(f"Added {col_name}")
        
        return self.df
    
    def add_lag_features(self, columns: List[str] = ['Close'], lags: List[int] = [1, 2, 3]) -> pd.DataFrame:
        """
        Add lagged features for specified columns.
        
        Args:
            columns: List of column names to create lags for
            lags: List of lag periods
            
        Returns:
            DataFrame with lagged features
        """
        for col in columns:
            if col not in self.df.columns:
                logger.warning(f"Column {col} not found, skipping")
                continue
                
            for lag in lags:
                lag_col_name = f'{col}_Lag_{lag}'
                self.df[lag_col_name] = self.df[col].shift(lag)
                logger.info(f"Added {lag_col_name}")
        
        return self.df
    
    def add_time_features(self) -> pd.DataFrame:
        """
        Add time-based features from the Date column.
        
        Returns:
            DataFrame with time features
        """
        if 'Date' not in self.df.columns:
            logger.warning("No 'Date' column found")
            return self.df
        
        # Ensure Date is datetime
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        
        # Extract time features
        self.df['Year'] = self.df['Date'].dt.year
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Day'] = self.df['Date'].dt.day
        self.df['DayOfWeek'] = self.df['Date'].dt.dayofweek
        self.df['Quarter'] = self.df['Date'].dt.quarter
        self.df['DayOfYear'] = self.df['Date'].dt.dayofyear
        
        # Is month end/start
        self.df['IsMonthEnd'] = self.df['Date'].dt.is_month_end.astype(int)
        self.df['IsMonthStart'] = self.df['Date'].dt.is_month_start.astype(int)
        
        logger.info("Added time-based features")
        return self.df
    
    def add_target_variable(self, target_type: str = 'regression') -> pd.DataFrame:
        """
        Add target variable for prediction.
        
        Args:
            target_type: 'regression' for price prediction or 'classification' for direction
            
        Returns:
            DataFrame with target column
        """
        if target_type == 'regression':
            # Target is next day's closing price
            self.df['Target'] = self.df['Close'].shift(-1)
            logger.info("Added regression target (next day close price)")
            
        elif target_type == 'classification':
            # Target is whether price will go up (1) or down (0)
            self.df['Target'] = (self.df['Close'].shift(-1) > self.df['Close']).astype(int)
            logger.info("Added classification target (price direction)")
        
        else:
            raise ValueError("target_type must be 'regression' or 'classification'")
        
        return self.df
    
    def create_all_features(self, target_type: str = 'regression') -> pd.DataFrame:
        """
        Create all available features.
        
        Args:
            target_type: Type of target variable to create
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Creating all features...")
        
        # Add all technical indicators
        self.add_moving_averages([7, 21, 50])
        self.add_exponential_moving_averages([12, 26])
        self.add_rsi(14)
        self.add_macd()
        self.add_bollinger_bands()
        self.add_returns()
        self.add_volatility()
        self.add_volume_features()
        self.add_price_momentum([1, 5, 10])
        self.add_time_features()
        
        # Add target variable
        self.add_target_variable(target_type)
        
        # Drop rows with NaN values (created by rolling windows)
        initial_rows = len(self.df)
        self.df.dropna(inplace=True)
        final_rows = len(self.df)
        
        logger.info(f"Feature engineering complete. Dropped {initial_rows - final_rows} rows with NaN")
        logger.info(f"Final dataset shape: {self.df.shape}")
        
        return self.df
    
    def get_feature_names(self, exclude: List[str] = ['Date', 'Target']) -> List[str]:
        """
        Get list of feature column names.
        
        Args:
            exclude: List of columns to exclude
            
        Returns:
            List of feature column names
        """
        return [col for col in self.df.columns if col not in exclude]


def main():
    """
    Demonstration of feature engineering.
    """
    # Create sample data
    from src.data_loader import StockDataLoader
    
    loader = StockDataLoader(tickers=['AAPL'], start_date='2020-01-01')
    df = loader.fetch_stock_data('AAPL', save=False)
    
    print("\nOriginal Data Shape:", df.shape)
    print("\nOriginal Columns:", df.columns.tolist())
    
    # Engineer features
    engineer = FeatureEngineer(df)
    df_features = engineer.create_all_features(target_type='regression')
    
    print("\n" + "="*50)
    print("FEATURE ENGINEERING RESULTS")
    print("="*50)
    print(f"\nFinal Data Shape: {df_features.shape}")
    print(f"\nTotal Features: {len(engineer.get_feature_names())}")
    print("\nSample Features:")
    print(df_features.head())
    
    print("\nFeature Names:")
    for i, feat in enumerate(engineer.get_feature_names(), 1):
        print(f"  {i}. {feat}")


if __name__ == "__main__":
    main()
