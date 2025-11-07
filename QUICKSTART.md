# Quick Start Guide

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd stock-market
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Quick Usage

### 1. Launch Web Application

```bash
streamlit run app/streamlit_app.py
```

Open browser to `http://localhost:8501`

### 2. Train Models via Command Line

```bash
# Train regression models for Apple stock
python main.py --ticker AAPL --task regression

# Train classification models for Microsoft
python main.py --ticker MSFT --task classification

# Train specific model
python main.py --ticker TSLA --task regression --models lstm
```

### 3. Python Script Example

```python
from src.data_loader import StockDataLoader
from src.feature_engineering import FeatureEngineer
from src.preprocessing import DataPreprocessor
from src.train_regression import RegressionModels

# Load data
loader = StockDataLoader(['AAPL'], start_date='2020-01-01')
df = loader.fetch_stock_data('AAPL')

# Engineer features
engineer = FeatureEngineer(df)
df_features = engineer.create_all_features(target_type='regression')

# Preprocess
preprocessor = DataPreprocessor()
df_clean = preprocessor.handle_missing_values(df_features)

feature_cols = engineer.get_feature_names(exclude=['Date', 'Target'])
X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
    df_clean, feature_cols, 'Target'
)

# Train model
models = RegressionModels()
result = models.train_random_forest(X_train, y_train, X_val, y_val)

print(f"Validation RMSE: {result['val_metrics']['RMSE']:.4f}")
print(f"Validation R²: {result['val_metrics']['R2']:.4f}")
```

## Common Tasks

### Change Stock Ticker

Edit `config.yaml`:
```yaml
data:
  tickers: [AAPL, MSFT, TSLA, GOOGL, AMZN]
  default_ticker: MSFT
```

### Adjust Model Parameters

Edit `config.yaml`:
```yaml
models:
  regression:
    random_forest:
      n_estimators: 200
      max_depth: 15
```

### Add New Technical Indicators

Edit `src/feature_engineering.py` and add your custom indicator function.

## Troubleshooting

**Issue**: ModuleNotFoundError
- **Solution**: Ensure virtual environment is activated and dependencies installed

**Issue**: yfinance data not loading
- **Solution**: Check internet connection, try different date range

**Issue**: Out of memory during LSTM training
- **Solution**: Reduce batch_size or sequence_length in config.yaml

**Issue**: Streamlit port already in use
- **Solution**: Run with different port: `streamlit run app/streamlit_app.py --server.port 8502`

## Next Steps

- Explore the Jupyter notebook: `jupyter notebook notebooks/EDA.ipynb`
- Read full documentation in README.md
- Experiment with different models and parameters
- Try different stocks and date ranges

## Support

For issues, create an issue in the repository or check existing documentation.

---

**Note**: This is for educational purposes only. Do not use for actual trading.
