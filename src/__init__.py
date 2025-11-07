"""
Stock Market Prediction System
===============================
A comprehensive AI-driven system for stock price and trend prediction.

Modules:
    - data_loader: Fetch stock data from Yahoo Finance
    - feature_engineering: Create technical indicators
    - preprocessing: Data preprocessing and scaling
    - train_regression: Regression model training
    - train_classification: Classification model training
    - evaluate: Model evaluation utilities
    - visualize: Visualization functions
"""

__version__ = '1.0.0'
__author__ = 'AI Stock Prediction System'

from .data_loader import StockDataLoader
from .feature_engineering import FeatureEngineer
from .preprocessing import DataPreprocessor
from .train_regression import RegressionModels
from .train_classification import ClassificationModels
from .evaluate import ModelEvaluator
from .visualize import StockVisualizer

__all__ = [
    'StockDataLoader',
    'FeatureEngineer',
    'DataPreprocessor',
    'RegressionModels',
    'ClassificationModels',
    'ModelEvaluator',
    'StockVisualizer'
]
