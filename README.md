# 📈 AI-Driven Stock Market Price and Trend Prediction System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-ready, end-to-end machine learning system that predicts stock prices and market trends using advanced deep learning and ensemble methods.

## 🎯 Project Overview

This system leverages state-of-the-art AI techniques to:
- **Predict future stock prices** (Regression task) using Linear Regression, Random Forest, and LSTM networks
- **Forecast market trends** (Classification task) predicting Up/Down movements using Logistic Regression, XGBoost, and LSTM
- **Analyze technical indicators** including Moving Averages, RSI, MACD, Bollinger Bands, and more
- **Provide interactive visualizations** through a modern Streamlit web dashboard

## ✨ Key Features

### 🤖 Multiple ML Models
- **Regression Models**: Linear Regression, Random Forest, LSTM Neural Networks
- **Classification Models**: Logistic Regression, XGBoost, LSTM Binary Classifier
- **Performance Metrics**: MAE, RMSE, R², Accuracy, Precision, Recall, F1-Score

### 📊 Comprehensive Feature Engineering
- **Technical Indicators**: Moving Averages (MA7, MA21, MA50), Exponential Moving Averages (EMA12, EMA26)
- **Momentum Indicators**: RSI, MACD, Momentum
- **Volatility Metrics**: ATR, Bollinger Bands, Historical Volatility
- **Volume Analysis**: Volume MA, Volume Ratio, OBV
- **Price Features**: Daily Returns, Log Returns, Lag Features

### 🎨 Interactive Dashboard
- Real-time stock data fetching via Yahoo Finance
- Dynamic model training and evaluation
- Interactive charts with Plotly
- Feature importance visualization
- Confusion matrices for classification
- Training history plots

### 🏗️ Production-Ready Architecture
- Modular, clean code structure following best practices
- Comprehensive logging and error handling
- Model persistence and loading
- Scalable preprocessing pipeline
- Configurable via YAML files

## 📁 Project Structure

```
stock-market/
│
├── data/                      # Stored CSV files
│   └── *.csv                  # Downloaded stock data
│
├── models/                    # Trained model files
│   ├── *.pkl                  # Scikit-learn models
│   └── *.keras                # TensorFlow/Keras models
│
├── notebooks/                 # Jupyter notebooks
│   └── EDA.ipynb             # Exploratory Data Analysis
│
├── src/                       # Source code modules
│   ├── data_loader.py        # Data fetching with yfinance
│   ├── feature_engineering.py # Technical indicator calculations
│   ├── preprocessing.py       # Data preprocessing & scaling
│   ├── train_regression.py   # Regression model training
│   ├── train_classification.py # Classification model training
│   ├── evaluate.py           # Model evaluation utilities
│   └── visualize.py          # Visualization functions
│
├── app/                       # Web application
│   └── streamlit_app.py      # Streamlit dashboard
│
├── logs/                      # Application logs
│
├── config.yaml               # Configuration file
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
└── README.md                # This file
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git (optional)

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd stock-market
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- **Data Science**: numpy, pandas, scikit-learn
- **Deep Learning**: tensorflow, keras
- **Financial Data**: yfinance
- **ML Models**: xgboost
- **Visualization**: matplotlib, seaborn, plotly
- **Web Framework**: streamlit
- **Utilities**: ta, joblib, pyyaml, tqdm

## 💻 Usage

### Option 1: Streamlit Web Application (Recommended)

Launch the interactive dashboard:

```bash
streamlit run app/streamlit_app.py
```

Then open your browser to `http://localhost:8501`

**Dashboard Features:**
1. Select stock ticker (AAPL, MSFT, TSLA, GOOG)
2. Choose date range
3. Select prediction type (Regression or Classification)
4. Pick model (Linear, Random Forest, XGBoost, LSTM)
5. Click "Load Data & Train Model"
6. View real-time predictions and metrics

### Option 2: Python Scripts

#### Fetch Stock Data

```python
from src.data_loader import StockDataLoader

loader = StockDataLoader(
    tickers=['AAPL', 'MSFT'],
    start_date='2015-01-01'
)
stock_data = loader.fetch_multiple_stocks(save=True)
```

#### Engineer Features

```python
from src.feature_engineering import FeatureEngineer

engineer = FeatureEngineer(df)
df_features = engineer.create_all_features(target_type='regression')
```

#### Train Regression Models

```python
from src.train_regression import RegressionModels

reg_models = RegressionModels()

# Linear Regression
lr_result = reg_models.train_linear_regression(X_train, y_train, X_val, y_val)

# Random Forest
rf_result = reg_models.train_random_forest(X_train, y_train, X_val, y_val)

# LSTM
lstm_result = reg_models.train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
```

#### Train Classification Models

```python
from src.train_classification import ClassificationModels

clf_models = ClassificationModels()

# Logistic Regression
lr_result = clf_models.train_logistic_regression(X_train, y_train, X_val, y_val)

# XGBoost
xgb_result = clf_models.train_xgboost(X_train, y_train, X_val, y_val)

# LSTM Classifier
lstm_result = clf_models.train_lstm(X_train_seq, y_train_seq, X_val_seq, y_val_seq)
```

### Option 3: Jupyter Notebooks

```bash
jupyter notebook notebooks/EDA.ipynb
```

## 📊 Model Architecture

### Regression Models

#### 1. Linear Regression
- **Type**: Baseline model
- **Use Case**: Quick predictions with interpretable coefficients
- **Pros**: Fast, interpretable
- **Cons**: Assumes linear relationships

#### 2. Random Forest Regressor
- **Trees**: 100 estimators
- **Max Depth**: 10
- **Features**: Supports non-linear patterns
- **Pros**: Robust to outliers, feature importance
- **Cons**: Memory intensive

#### 3. LSTM Neural Network
- **Architecture**:
  - LSTM Layer 1: 64 units, return sequences
  - Dropout: 0.2
  - LSTM Layer 2: 32 units
  - Dropout: 0.2
  - Dense: 32 units (ReLU)
  - Output: 1 unit (linear)
- **Sequence Length**: 60 days
- **Optimizer**: Adam
- **Loss**: MSE
- **Pros**: Captures temporal patterns
- **Cons**: Requires more data, longer training

### Classification Models

#### 1. Logistic Regression
- **Type**: Probabilistic binary classifier
- **Max Iterations**: 1000
- **Pros**: Fast, probabilistic outputs
- **Cons**: Linear decision boundary

#### 2. XGBoost Classifier
- **Estimators**: 100
- **Max Depth**: 6
- **Learning Rate**: 0.1
- **Pros**: High accuracy, feature importance
- **Cons**: Risk of overfitting

#### 3. LSTM Binary Classifier
- **Architecture**:
  - LSTM Layer 1: 50 units, return sequences
  - Dropout: 0.2
  - LSTM Layer 2: 25 units
  - Dropout: 0.2
  - Dense: 32 units (ReLU)
  - Output: 1 unit (sigmoid)
- **Loss**: Binary Crossentropy
- **Metrics**: Accuracy, AUC
- **Pros**: Temporal pattern recognition
- **Cons**: Longer training time

## 📈 Performance Metrics

### Regression Metrics
- **MAE (Mean Absolute Error)**: Average prediction error
- **RMSE (Root Mean Square Error)**: Penalizes larger errors
- **R² Score**: Proportion of variance explained
- **MAPE (Mean Absolute Percentage Error)**: Percentage error

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction reliability
- **Recall**: True positive capture rate
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed prediction breakdown
- **ROC-AUC**: Model discrimination ability

## 🎓 Technical Indicators Explained

### Moving Averages (MA)
Smooths price data by creating an average over different periods. Helps identify trends.

### Exponential Moving Average (EMA)
Weighted average giving more importance to recent prices. More responsive to changes.

### Relative Strength Index (RSI)
Momentum oscillator (0-100). Values >70 indicate overbought, <30 indicate oversold.

### MACD (Moving Average Convergence Divergence)
Shows relationship between two moving averages. Used to spot trend changes.

### Bollinger Bands
Volatility indicator. Price touching upper band suggests overbought, lower band suggests oversold.

### Average True Range (ATR)
Measures market volatility. Higher values indicate more volatility.

## ⚙️ Configuration

Edit `config.yaml` to customize:

```yaml
data:
  tickers: [AAPL, MSFT, TSLA, GOOG]
  start_date: "2015-01-01"
  
features:
  moving_averages: [7, 21, 50]
  rsi_period: 14
  
models:
  random_state: 42
  test_size: 0.15
  validation_size: 0.15
```

## 🔄 Workflow

1. **Data Collection**: Fetch historical stock data from Yahoo Finance
2. **Feature Engineering**: Calculate 30+ technical indicators
3. **Preprocessing**: Handle missing values, scale features, create sequences
4. **Model Training**: Train multiple models with early stopping
5. **Evaluation**: Calculate comprehensive metrics
6. **Visualization**: Generate interactive charts
7. **Prediction**: Make future predictions with best model

## 🛡️ Best Practices Implemented

- ✅ **Modular Design**: Each component in separate module
- ✅ **Type Hints**: Function signatures with type annotations
- ✅ **Documentation**: Comprehensive docstrings
- ✅ **Error Handling**: Try-except blocks with logging
- ✅ **Data Validation**: Input validation and sanity checks
- ✅ **Reproducibility**: Fixed random seeds
- ✅ **Scalability**: Efficient data handling
- ✅ **Testing Ready**: Structured for unit tests

## 🚢 Deployment Options

### Local Deployment
Already covered in Installation section.

### Cloud Deployment (Streamlit Cloud)

1. Push code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy your repository
4. Set Python version to 3.8+
5. Point to `app/streamlit_app.py`

### Docker Deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py"]
```

Build and run:

```bash
docker build -t stock-predictor .
docker run -p 8501:8501 stock-predictor
```

## 📚 Dependencies

### Core Libraries
- **numpy** (1.24.3): Numerical computations
- **pandas** (2.0.3): Data manipulation
- **scikit-learn** (1.3.0): ML algorithms and preprocessing

### Deep Learning
- **tensorflow** (2.15.0): Neural network framework
- **keras** (2.15.0): High-level neural network API

### ML Models
- **xgboost** (3.1.0): Gradient boosting framework

### Data Source
- **yfinance** (0.2.66): Yahoo Finance data fetcher

### Visualization
- **matplotlib** (3.7.2): Static plots
- **seaborn** (0.12.2): Statistical visualizations
- **plotly** (5.17.0): Interactive charts

### Web Framework
- **streamlit** (1.28.0): Web dashboard

## 🎯 Use Cases

1. **Portfolio Analysis**: Evaluate stock performance predictions
2. **Trading Strategy Development**: Test algorithmic strategies
3. **Risk Assessment**: Understand volatility and trends
4. **Educational**: Learn ML and financial analysis
5. **Research**: Experiment with features and models

## ⚠️ Disclaimer

**IMPORTANT**: This project is for educational and research purposes only. 

- ❌ **DO NOT** use for real trading or investment decisions
- ❌ Past performance does not guarantee future results
- ❌ Stock markets are inherently unpredictable
- ✅ Always consult with financial advisors for investment decisions
- ✅ Use at your own risk

## 🔮 Future Enhancements

- [ ] Add sentiment analysis from news/social media
- [ ] Implement portfolio optimization
- [ ] Real-time predictions with live data streaming
- [ ] Additional models (Transformer, GRU, Attention mechanisms)
- [ ] Multi-stock correlation analysis
- [ ] Backtesting framework
- [ ] Risk management metrics (Sharpe ratio, VaR)
- [ ] Database integration for historical storage
- [ ] REST API for predictions
- [ ] Mobile app interface

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👨‍💻 Author

AI Stock Prediction System
- **Built with**: Python, TensorFlow, Streamlit
- **Year**: 2025

## 🙏 Acknowledgments

- **Yahoo Finance** for providing free financial data API
- **TensorFlow Team** for the deep learning framework
- **XGBoost Developers** for the gradient boosting library
- **Streamlit** for the web framework
- **Open Source Community** for all the amazing libraries

## 📞 Support

For issues, questions, or suggestions:
- 📧 Create an issue in the repository
- 📚 Check the documentation
- 💬 Review closed issues for solutions

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ and Python

</div>
