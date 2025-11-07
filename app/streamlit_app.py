"""
Streamlit Web Application
==========================
Interactive dashboard for stock market prediction system.

Author: AI Stock Prediction System
Date: 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import yaml
import os
import sys
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data_loader import StockDataLoader
from src.feature_engineering import FeatureEngineer
from src.preprocessing import DataPreprocessor
from src.train_regression import RegressionModels
from src.train_classification import ClassificationModels
from src.visualize import StockVisualizer
import plotly.graph_objects as go


# Page configuration
st.set_page_config(
    page_title="AI Stock Market Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_config():
    """Load configuration file."""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

@st.cache_data
def load_stock_data(ticker, start_date, end_date):
    """Load stock data with caching."""
    loader = StockDataLoader([ticker], start_date, end_date)
    df = loader.fetch_stock_data(ticker, save=False)
    return df

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 AI-Driven Stock Market Prediction System</h1>', 
                unsafe_allow_html=True)
    
    # Load configuration
    try:
        config = load_config()
    except:
        config = {
            'data': {
                'tickers': ['AAPL', 'MSFT', 'TSLA', 'GOOG'],
                'default_ticker': 'AAPL'
            }
        }
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # Stock selection
    tickers = config['data']['tickers']
    selected_ticker = st.sidebar.selectbox(
        "Select Stock Ticker",
        tickers,
        index=tickers.index(config['data']['default_ticker'])
    )
    
    # Date range
    st.sidebar.subheader("📅 Date Range")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*5)  # 5 years
    
    date_start = st.sidebar.date_input("Start Date", start_date)
    date_end = st.sidebar.date_input("End Date", end_date)
    
    # Prediction type
    st.sidebar.subheader("🎯 Prediction Type")
    pred_type = st.sidebar.radio(
        "Choose prediction task:",
        ["Price Prediction (Regression)", "Trend Prediction (Classification)"]
    )
    
    # Model selection
    if "Regression" in pred_type:
        model_name = st.sidebar.selectbox(
            "Select Model",
            ["Linear Regression", "Random Forest", "LSTM"]
        )
    else:
        model_name = st.sidebar.selectbox(
            "Select Model",
            ["Logistic Regression", "XGBoost", "LSTM"]
        )
    
    # Load data button
    if st.sidebar.button("🚀 Load Data & Train Model", type="primary"):
        
        with st.spinner(f"Loading data for {selected_ticker}..."):
            try:
                # Load data
                df = load_stock_data(selected_ticker, str(date_start), str(date_end))
                
                if df.empty:
                    st.error("No data available for the selected stock and date range.")
                    return
                
                st.success(f"✅ Loaded {len(df)} days of data for {selected_ticker}")
                
                # Display data summary
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Latest Close", f"${df['Close'].iloc[-1]:.2f}")
                with col2:
                    price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                    st.metric("Daily Change", f"${price_change:.2f}", 
                             f"{(price_change/df['Close'].iloc[-2]*100):.2f}%")
                with col3:
                    st.metric("52W High", f"${df['Close'].max():.2f}")
                with col4:
                    st.metric("52W Low", f"${df['Close'].min():.2f}")
                
                # Display raw data
                with st.expander("📊 View Raw Data"):
                    st.dataframe(df.tail(100), use_container_width=True)
                
                # Feature engineering
                with st.spinner("Engineering features..."):
                    engineer = FeatureEngineer(df)
                    target_type = 'regression' if 'Regression' in pred_type else 'classification'
                    df_features = engineer.create_all_features(target_type=target_type)
                    
                    feature_cols = engineer.get_feature_names(exclude=['Date', 'Target'])
                    st.success(f"✅ Created {len(feature_cols)} features")
                
                # Visualizations
                st.subheader("📈 Technical Analysis")
                
                # Price chart with indicators
                visualizer = StockVisualizer()
                fig_indicators = visualizer.plot_stock_with_indicators(df_features, selected_ticker)
                st.plotly_chart(fig_indicators, use_container_width=True)
                
                # Model training
                st.subheader(f"🤖 Training {model_name} Model")
                
                preprocessor = DataPreprocessor()
                df_clean = preprocessor.handle_missing_values(df_features)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                if "LSTM" in model_name:
                    # LSTM training
                    status_text.text("Preparing sequences for LSTM...")
                    progress_bar.progress(25)
                    
                    lstm_data = preprocessor.prepare_data_for_lstm(
                        df_clean, feature_cols, 'Target', sequence_length=60
                    )
                    
                    progress_bar.progress(50)
                    status_text.text("Training LSTM model...")
                    
                    if "Regression" in pred_type:
                        reg_models = RegressionModels()
                        result = reg_models.train_lstm(
                            lstm_data['X_train'], lstm_data['y_train'],
                            lstm_data['X_val'], lstm_data['y_val'],
                            epochs=30
                        )
                    else:
                        clf_models = ClassificationModels()
                        result = clf_models.train_lstm(
                            lstm_data['X_train'], lstm_data['y_train'].astype(int),
                            lstm_data['X_val'], lstm_data['y_val'].astype(int),
                            epochs=30
                        )
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Model training complete!")
                    
                    # Display metrics
                    st.subheader("📊 Model Performance")
                    metrics = result['val_metrics']
                    
                    if "Regression" in pred_type:
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("MAE", f"{metrics['MAE']:.4f}")
                        col2.metric("RMSE", f"{metrics['RMSE']:.4f}")
                        col3.metric("R²", f"{metrics['R2']:.4f}")
                        col4.metric("MAPE", f"{metrics['MAPE']:.2f}%")
                    else:
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
                        col2.metric("Precision", f"{metrics['Precision']:.4f}")
                        col3.metric("Recall", f"{metrics['Recall']:.4f}")
                        col4.metric("F1 Score", f"{metrics['F1']:.4f}")
                    
                    # Plot training history
                    if 'history' in result:
                        fig_history = visualizer.plot_training_history(
                            result['history'], 
                            f"{model_name} Training History"
                        )
                        st.pyplot(fig_history)
                    
                    # Predictions
                    st.subheader("🔮 Predictions")
                    
                    if "Regression" in pred_type:
                        y_pred = result['model'].predict(lstm_data['X_test'], verbose=0)
                        y_test = lstm_data['y_test']
                        
                        # Inverse transform
                        y_pred_original = preprocessor.inverse_transform_target(y_pred)
                        y_test_original = preprocessor.inverse_transform_target(y_test)
                        
                        # Create prediction dataframe
                        pred_df = pd.DataFrame({
                            'Actual': y_test_original.flatten()[:100],
                            'Predicted': y_pred_original.flatten()[:100]
                        })
                        
                        fig_pred = visualizer.plot_interactive_predictions(
                            pred_df, 
                            f"{selected_ticker} - Actual vs Predicted Prices"
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
                    
                    else:
                        # Classification predictions
                        y_proba = result['model'].predict(lstm_data['X_test'], verbose=0)
                        y_pred = (y_proba > 0.5).astype(int)
                        y_test = lstm_data['y_test'].astype(int)
                        
                        # Confusion matrix
                        from sklearn.metrics import confusion_matrix
                        cm = confusion_matrix(y_test, y_pred)
                        fig_cm = visualizer.plot_confusion_matrix(
                            cm, 
                            f"{model_name} - Confusion Matrix"
                        )
                        st.pyplot(fig_cm)
                
                else:
                    # Traditional ML models
                    status_text.text("Preparing data...")
                    progress_bar.progress(25)
                    
                    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
                        df_clean, feature_cols, 'Target'
                    )
                    X_train_sc, X_val_sc, X_test_sc = preprocessor.scale_features(
                        X_train, X_val, X_test
                    )
                    
                    progress_bar.progress(50)
                    status_text.text(f"Training {model_name}...")
                    
                    if "Regression" in pred_type:
                        y_train_sc, y_val_sc, y_test_sc = preprocessor.scale_target(
                            y_train, y_val, y_test
                        )
                        
                        reg_models = RegressionModels()
                        
                        if "Linear" in model_name:
                            result = reg_models.train_linear_regression(
                                X_train_sc, y_train_sc, X_val_sc, y_val_sc
                            )
                        else:  # Random Forest
                            result = reg_models.train_random_forest(
                                X_train_sc, y_train_sc, X_val_sc, y_val_sc
                            )
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Model training complete!")
                        
                        # Display metrics
                        st.subheader("📊 Model Performance")
                        metrics = result['val_metrics']
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("MAE", f"{metrics['MAE']:.4f}")
                        col2.metric("RMSE", f"{metrics['RMSE']:.4f}")
                        col3.metric("R²", f"{metrics['R2']:.4f}")
                        col4.metric("MAPE", f"{metrics['MAPE']:.2f}%")
                        
                        # Feature importance for Random Forest
                        if "Random" in model_name and 'feature_importance' in result:
                            st.subheader("🔍 Feature Importance")
                            fig_imp = visualizer.plot_feature_importance(
                                feature_cols, 
                                result['feature_importance']
                            )
                            st.pyplot(fig_imp)
                        
                        # Predictions
                        st.subheader("🔮 Predictions")
                        y_pred_sc = result['model'].predict(X_test_sc)
                        
                        y_pred_original = preprocessor.inverse_transform_target(
                            y_pred_sc.reshape(-1, 1)
                        )
                        
                        pred_df = pd.DataFrame({
                            'Actual': y_test.flatten()[:100],
                            'Predicted': y_pred_original.flatten()[:100]
                        })
                        
                        fig_pred = visualizer.plot_interactive_predictions(
                            pred_df,
                            f"{selected_ticker} - Actual vs Predicted Prices"
                        )
                        st.plotly_chart(fig_pred, use_container_width=True)
                    
                    else:
                        # Classification
                        y_train_int = y_train.astype(int)
                        y_val_int = y_val.astype(int)
                        y_test_int = y_test.astype(int)
                        
                        clf_models = ClassificationModels()
                        
                        if "Logistic" in model_name:
                            result = clf_models.train_logistic_regression(
                                X_train_sc, y_train_int, X_val_sc, y_val_int
                            )
                        else:  # XGBoost
                            result = clf_models.train_xgboost(
                                X_train_sc, y_train_int, X_val_sc, y_val_int
                            )
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Model training complete!")
                        
                        # Display metrics
                        st.subheader("📊 Model Performance")
                        metrics = result['val_metrics']
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
                        col2.metric("Precision", f"{metrics['Precision']:.4f}")
                        col3.metric("Recall", f"{metrics['Recall']:.4f}")
                        col4.metric("F1 Score", f"{metrics['F1']:.4f}")
                        
                        # Confusion matrix
                        st.subheader("🎯 Confusion Matrix")
                        fig_cm = visualizer.plot_confusion_matrix(
                            metrics['Confusion Matrix'],
                            f"{model_name} - Confusion Matrix"
                        )
                        st.pyplot(fig_cm)
                        
                        # Feature importance for XGBoost
                        if "XGBoost" in model_name and 'feature_importance' in result:
                            st.subheader("🔍 Feature Importance")
                            fig_imp = visualizer.plot_feature_importance(
                                feature_cols,
                                result['feature_importance']
                            )
                            st.pyplot(fig_imp)
                
            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")
                st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>AI-Driven Stock Market Prediction System | Built with Streamlit, TensorFlow, and XGBoost</p>
        <p>⚠️ Disclaimer: This tool is for educational purposes only. Do not use for actual trading decisions.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
