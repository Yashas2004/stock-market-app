"""
Data Loader Module
==================
This module handles fetching stock market data from Yahoo Finance using yfinance.
It supports multiple tickers and configurable date ranges.

Author: AI Stock Prediction System
Date: 2025
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
import os
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class StockDataLoader:
    """
    A class to download and manage stock market data from Yahoo Finance.
    
    Attributes:
        tickers (List[str]): List of stock ticker symbols
        start_date (str): Start date for data fetching (YYYY-MM-DD)
        end_date (str): End date for data fetching (YYYY-MM-DD)
        data_dir (str): Directory to save downloaded data
    """
    
    def __init__(
        self,
        tickers: List[str],
        start_date: str = "2015-01-01",
        end_date: Optional[str] = None,
        data_dir: str = "data"
    ):
        """
        Initialize the StockDataLoader.
        
        Args:
            tickers: List of stock ticker symbols (e.g., ['AAPL', 'MSFT'])
            start_date: Start date for historical data
            end_date: End date for historical data (defaults to today)
            data_dir: Directory to store downloaded data
        """
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.data_dir = data_dir
        
        # Create data directory if it doesn't exist
        os.makedirs(self.data_dir, exist_ok=True)
        
        logger.info(f"Initialized StockDataLoader for {len(tickers)} tickers")
        logger.info(f"Date range: {self.start_date} to {self.end_date}")
    
    def fetch_stock_data(self, ticker: str, save: bool = True) -> pd.DataFrame:
        """
        Fetch stock data for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            save: Whether to save the data to CSV
            
        Returns:
            DataFrame containing stock data with columns:
            ['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        """
        try:
            logger.info(f"Fetching data for {ticker}...")
            
            # Download data using yfinance
            stock = yf.Ticker(ticker)
            df = stock.history(start=self.start_date, end=self.end_date)
            
            if df.empty:
                logger.warning(f"No data found for {ticker}")
                return pd.DataFrame()
            
            # Reset index to make Date a column
            df.reset_index(inplace=True)
            
            # Rename columns for consistency
            df.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume', 
                         'Dividends', 'Stock Splits']
            
            # Drop unnecessary columns
            df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
            
            # Add Adj Close (same as Close for consistency with older yfinance versions)
            df['Adj Close'] = df['Close']
            
            # Reorder columns
            df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']]
            
            # Sort by date
            df.sort_values('Date', inplace=True)
            df.reset_index(drop=True, inplace=True)
            
            logger.info(f"Successfully fetched {len(df)} rows for {ticker}")
            
            # Save to CSV if requested
            if save:
                filepath = os.path.join(self.data_dir, f"{ticker}_data.csv")
                df.to_csv(filepath, index=False)
                logger.info(f"Saved data to {filepath}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {ticker}: {str(e)}")
            raise
    
    def fetch_multiple_stocks(self, save: bool = True) -> dict:
        """
        Fetch stock data for multiple tickers.
        
        Args:
            save: Whether to save the data to CSV files
            
        Returns:
            Dictionary with ticker symbols as keys and DataFrames as values
        """
        stock_data = {}
        
        for ticker in self.tickers:
            try:
                df = self.fetch_stock_data(ticker, save=save)
                if not df.empty:
                    stock_data[ticker] = df
            except Exception as e:
                logger.error(f"Failed to fetch {ticker}: {str(e)}")
                continue
        
        logger.info(f"Successfully fetched data for {len(stock_data)}/{len(self.tickers)} tickers")
        return stock_data
    
    def load_local_data(self, ticker: str) -> pd.DataFrame:
        """
        Load previously downloaded stock data from local CSV file.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            DataFrame containing stock data
        """
        filepath = os.path.join(self.data_dir, f"{ticker}_data.csv")
        
        if not os.path.exists(filepath):
            logger.warning(f"No local data found for {ticker}. Fetching from API...")
            return self.fetch_stock_data(ticker, save=True)
        
        try:
            df = pd.read_csv(filepath)
            df['Date'] = pd.to_datetime(df['Date'])
            logger.info(f"Loaded {len(df)} rows from {filepath}")
            return df
        except Exception as e:
            logger.error(f"Error loading local data for {ticker}: {str(e)}")
            raise
    
    def get_stock_info(self, ticker: str) -> dict:
        """
        Get detailed information about a stock.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dictionary containing stock information
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Extract relevant information
            stock_info = {
                'ticker': ticker,
                'name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 'N/A'),
                'currency': info.get('currency', 'USD'),
                'exchange': info.get('exchange', 'N/A')
            }
            
            return stock_info
            
        except Exception as e:
            logger.error(f"Error fetching info for {ticker}: {str(e)}")
            return {'ticker': ticker, 'error': str(e)}
    
    def validate_data(self, df: pd.DataFrame) -> Tuple[bool, str]:
        """
        Validate the integrity of downloaded stock data.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, message)
        """
        if df.empty:
            return False, "DataFrame is empty"
        
        required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return False, f"Missing required columns: {missing_columns}"
        
        # Check for missing values
        null_counts = df[required_columns].isnull().sum()
        if null_counts.any():
            return False, f"Data contains null values: {null_counts[null_counts > 0].to_dict()}"
        
        # Check for negative prices
        price_columns = ['Open', 'High', 'Low', 'Close', 'Adj Close']
        negative_prices = (df[price_columns] < 0).any()
        if negative_prices.any():
            return False, "Data contains negative prices"
        
        # Check for logical price relationships (High >= Low)
        if not (df['High'] >= df['Low']).all():
            return False, "Invalid price data: High < Low detected"
        
        return True, "Data validation successful"


def main():
    """
    Main function to demonstrate the StockDataLoader usage.
    """
    # Example configuration
    tickers = ['AAPL', 'MSFT', 'TSLA', 'GOOG']
    start_date = '2015-01-01'
    
    # Initialize loader
    loader = StockDataLoader(
        tickers=tickers,
        start_date=start_date
    )
    
    # Fetch data for all tickers
    print("Fetching stock data...")
    stock_data = loader.fetch_multiple_stocks(save=True)
    
    # Display summary
    print("\n" + "="*50)
    print("DATA SUMMARY")
    print("="*50)
    
    for ticker, df in stock_data.items():
        print(f"\n{ticker}:")
        print(f"  Rows: {len(df)}")
        print(f"  Date Range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"  Latest Close: ${df['Close'].iloc[-1]:.2f}")
        
        # Validate data
        is_valid, message = loader.validate_data(df)
        print(f"  Validation: {message}")
        
        # Get stock info
        info = loader.get_stock_info(ticker)
        print(f"  Company: {info.get('name', 'N/A')}")
        print(f"  Sector: {info.get('sector', 'N/A')}")


if __name__ == "__main__":
    main()
