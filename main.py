"""
Main Training Script
====================
Unified script to train all models and compare results.

Usage:
    python main.py --ticker AAPL --task regression
    python main.py --ticker MSFT --task classification --models all

Author: AI Stock Prediction System
Date: 2025
"""

import argparse
import logging
import yaml
import os
from datetime import datetime

from src.data_loader import StockDataLoader
from src.feature_engineering import FeatureEngineer
from src.preprocessing import DataPreprocessor
from src.train_regression import RegressionModels
from src.train_classification import ClassificationModels
from src.evaluate import ModelEvaluator
from src.visualize import StockVisualizer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main(args):
    """Main training pipeline."""
    
    logger.info("="*60)
    logger.info("AI Stock Market Prediction System - Training Pipeline")
    logger.info("="*60)
    
    # Load configuration
    config = load_config()
    
    # 1. Load Data
    logger.info(f"\n{'='*60}")
    logger.info("STEP 1: Loading Data")
    logger.info(f"{'='*60}")
    
    loader = StockDataLoader(
        tickers=[args.ticker],
        start_date=config['data']['start_date']
    )
    df = loader.fetch_stock_data(args.ticker, save=True)
    
    if df.empty:
        logger.error(f"Failed to load data for {args.ticker}")
        return
    
    logger.info(f"Loaded {len(df)} days of data for {args.ticker}")
    
    # 2. Feature Engineering
    logger.info(f"\n{'='*60}")
    logger.info("STEP 2: Feature Engineering")
    logger.info(f"{'='*60}")
    
    engineer = FeatureEngineer(df)
    df_features = engineer.create_all_features(target_type=args.task)
    
    feature_cols = engineer.get_feature_names(exclude=['Date', 'Target'])
    target_col = 'Target'
    
    logger.info(f"Created {len(feature_cols)} features")
    
    # 3. Preprocessing
    logger.info(f"\n{'='*60}")
    logger.info("STEP 3: Data Preprocessing")
    logger.info(f"{'='*60}")
    
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.handle_missing_values(df_features)
    
    # 4. Train Models
    logger.info(f"\n{'='*60}")
    logger.info(f"STEP 4: Training {args.task.upper()} Models")
    logger.info(f"{'='*60}")
    
    results = {}
    
    if args.task == 'regression':
        # Prepare data for traditional ML
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
            df_clean, feature_cols, target_col
        )
        X_train_sc, X_val_sc, X_test_sc = preprocessor.scale_features(X_train, X_val, X_test)
        y_train_sc, y_val_sc, y_test_sc = preprocessor.scale_target(y_train, y_val, y_test)
        
        # Prepare data for LSTM
        lstm_data = preprocessor.prepare_data_for_lstm(
            df_clean, feature_cols, target_col, 
            sequence_length=config['models']['regression']['lstm']['sequence_length']
        )
        
        # Initialize models
        reg_models = RegressionModels()
        
        # Train Linear Regression
        if 'linear' in args.models or args.models == 'all':
            logger.info("\n--- Training Linear Regression ---")
            lr_result = reg_models.train_linear_regression(
                X_train_sc, y_train_sc, X_val_sc, y_val_sc
            )
            results['Linear Regression'] = lr_result['val_metrics']
        
        # Train Random Forest
        if 'random_forest' in args.models or args.models == 'all':
            logger.info("\n--- Training Random Forest ---")
            rf_result = reg_models.train_random_forest(
                X_train_sc, y_train_sc, X_val_sc, y_val_sc,
                **config['models']['regression']['random_forest']
            )
            results['Random Forest'] = rf_result['val_metrics']
        
        # Train LSTM
        if 'lstm' in args.models or args.models == 'all':
            logger.info("\n--- Training LSTM ---")
            lstm_result = reg_models.train_lstm(
                lstm_data['X_train'], lstm_data['y_train'],
                lstm_data['X_val'], lstm_data['y_val'],
                **config['models']['regression']['lstm']
            )
            results['LSTM'] = lstm_result['val_metrics']
        
        # Compare models
        logger.info(f"\n{'='*60}")
        logger.info("STEP 5: Model Comparison")
        logger.info(f"{'='*60}")
        
        evaluator = ModelEvaluator()
        comparison_df = evaluator.compare_regression_models(results)
        
        # Save results
        comparison_df.to_csv(f'models/{args.ticker}_regression_comparison.csv', index=False)
        logger.info(f"\nResults saved to models/{args.ticker}_regression_comparison.csv")
        
    else:  # classification
        # Prepare data
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
            df_clean, feature_cols, target_col
        )
        X_train_sc, X_val_sc, X_test_sc = preprocessor.scale_features(X_train, X_val, X_test)
        
        y_train_int = y_train.astype(int)
        y_val_int = y_val.astype(int)
        
        # Prepare data for LSTM
        lstm_data = preprocessor.prepare_data_for_lstm(
            df_clean, feature_cols, target_col,
            sequence_length=config['models']['classification']['lstm']['sequence_length']
        )
        
        # Initialize models
        clf_models = ClassificationModels()
        
        # Train Logistic Regression
        if 'logistic' in args.models or args.models == 'all':
            logger.info("\n--- Training Logistic Regression ---")
            lr_result = clf_models.train_logistic_regression(
                X_train_sc, y_train_int, X_val_sc, y_val_int,
                **config['models']['classification']['logistic']
            )
            results['Logistic Regression'] = lr_result['val_metrics']
        
        # Train XGBoost
        if 'xgboost' in args.models or args.models == 'all':
            logger.info("\n--- Training XGBoost ---")
            xgb_result = clf_models.train_xgboost(
                X_train_sc, y_train_int, X_val_sc, y_val_int,
                **config['models']['classification']['xgboost']
            )
            results['XGBoost'] = xgb_result['val_metrics']
        
        # Train LSTM
        if 'lstm' in args.models or args.models == 'all':
            logger.info("\n--- Training LSTM Classifier ---")
            lstm_result = clf_models.train_lstm(
                lstm_data['X_train'], lstm_data['y_train'].astype(int),
                lstm_data['X_val'], lstm_data['y_val'].astype(int),
                **config['models']['classification']['lstm']
            )
            results['LSTM'] = lstm_result['val_metrics']
        
        # Compare models
        logger.info(f"\n{'='*60}")
        logger.info("STEP 5: Model Comparison")
        logger.info(f"{'='*60}")
        
        evaluator = ModelEvaluator()
        comparison_df = evaluator.compare_classification_models(results)
        
        # Save results
        comparison_df.to_csv(f'models/{args.ticker}_classification_comparison.csv', index=False)
        logger.info(f"\nResults saved to models/{args.ticker}_classification_comparison.csv")
    
    # Save preprocessor
    preprocessor.save_scalers(f'models/{args.ticker}_scaler')
    
    logger.info(f"\n{'='*60}")
    logger.info("Training Pipeline Complete!")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train stock prediction models')
    
    parser.add_argument('--ticker', type=str, default='AAPL',
                       help='Stock ticker symbol (default: AAPL)')
    parser.add_argument('--task', type=str, default='regression',
                       choices=['regression', 'classification'],
                       help='Prediction task (default: regression)')
    parser.add_argument('--models', type=str, default='all',
                       help='Models to train: all, linear, random_forest, logistic, xgboost, lstm')
    
    args = parser.parse_args()
    
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    main(args)
