"""
Fair Value Estimator Pipeline for Market Indices

This script implements a complete pipeline for estimating theoretical fair values
of market indices using multiple models and ensembling techniques.
"""

# Import required libraries
import yfinance as yf
import pandas as pd
import numpy as np
# from statsmodels.tsa.kalman import KalmanFilter
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import os

# =============================
# 1. Data Ingestion Module
# =============================
def load_data(ticker='SPX', start_date='2010-01-01', csv_path=None, save_path=None):
    """
    Load market data from yfinance and optional CSV files.
    Optionally save data to a CSV file in the specified path.
    """
    # Load yfinance data
    df = yf.download(ticker, start=start_date)
    
    # Save to CSV if save_path is provided
    if save_path:
        # Create the directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path)  # Save the DataFrame to CSV
    
    # Load proprietary data if available
    if csv_path and os.path.exists(csv_path):
        prop_data = pd.read_csv(csv_path)
        df = pd.merge(df, prop_data, on='Date', how='left')
    
    # Ensure date is datetime index
    df.index = pd.to_datetime(df.index)
    return df
df = load_data(
    ticker='SPX', 
    save_path='C:/Users/Electro Fatal/Desktop/predict/EMH/spx_data.csv'  # Replace with your desired folder path
)
# def load_data(ticker='SPX', start_date='2010-01-01', csv_path=None):
#     """
#     Load market data from yfinance and optional CSV files
    
#     Args:
#         ticker: Market index ticker symbol
#         start_date: Start date for data
#         csv_path: Path to CSV file with proprietary data
        
#     Returns:
#         DataFrame containing merged data
#     """
#     # Load yfinance data
#     df = yf.download(ticker, start=start_date)
    
#     # Load proprietary data if available
#     if csv_path and os.path.exists(csv_path):
#         prop_data = pd.read_csv(csv_path)
#         # Merge with yfinance data (example: merge on date)
#         df = pd.merge(df, prop_data, on='Date', how='left')
    
#     # Ensure date is datetime index
#     df.index = pd.to_datetime(df.index)
#     return df

# =============================
# 2. Fundamental Models Module
# =============================
def calculate_ddm(df, dividend_col='Dividends', growth_rate=0.05):
    """
    Dividend Discount Model implementation
    
    Args:
        df: DataFrame with dividend data
        dividend_col: Column name containing dividends
        growth_rate: Expected dividend growth rate
        
    Returns:
        Series of fair values
    """
    def calculate_ddm(df, dividend_col='Dividends', growth_rate=0.05):
        if dividend_col not in df.columns:
            print(f"Warning: '{dividend_col}' column not found. Skipping DDM.")
            return pd.Series(np.nan, index=df.index)  # Return NaN values
        else:
            df['Next_Div'] = df[dividend_col].shift(-1)
            # Calculate fair value using DDM formula
            df['DDM_Value'] = df['Next_Div'] / (growth_rate - df['Next_Div'].pct_change().mean())
            return df['DDM_Value']

def calculate_earnings_model(df, eps_col='EPS', payout_ratio=0.5):
    """
    Earnings-based valuation model
    
    Args:
        df: DataFrame with earnings data
        eps_col: Column name containing EPS
        payout_ratio: Average payout ratio
        
    Returns:
        Series of fair values
    """
    # Calculate book value per share
    # df['Book_Value'] = df['Book_Value']  # Assume this column exists
    # Calculate fair value using earnings multiple
    df['Earnings_Value'] = df[eps_col] / payout_ratio
    return df['Earnings_Value']


                            #  # Only calculate CAPE if EPS exists
                            # if 'EPS' in df.columns:
                            #     cape_ratios = calculate_cape(df)
                            # else:
                            #     print("EPS column not found. Skipping CAPE calculation.")
                            #     cape_ratios = pd.Series(np.nan, index=df.index)
def calculate_cape(df, eps_col='EPS', revenue_col='Revenue'):
    """
    Cyclically Adjusted P/E (CAPE) ratio calculation
    
    Args:
        df: DataFrame with EPS and revenue data
        eps_col: Column name containing EPS
        revenue_col: Column name containing revenue
        
    Returns:
        Series of CAPE ratios
    """
    # Calculate 10-year average EPS
    df['10Y_Avg_EPS'] = df[eps_col].rolling(252*10).mean()
    # Calculate CAPE ratio
    df['CAPE'] = df[eps_col] / df['10Y_Avg_EPS']
    return df['CAPE']

# =============================
# 3. Kalman Filter Module
# =============================
def kalman_filter_estimator(df, price_col='Close'):
    """
    Kalman filter-based fair value extraction
    
    Args:
        df: DataFrame with price data
        price_col: Column name containing prices
        
    Returns:
        Series of estimated fair values
    """
    # Define state and observation models (simplified example)
    # State: fair value + trend
    # Observation: market price
    
    # Initialize Kalman filter
    kf = KalmanFilter(
        n_dim_x=2,  # State dimension (fair value, trend)
        n_dim_z=1,  # Observation dimension (price)
        initial_state_mean=np.array([100, 0]),  # Initial fair value estimate
        initial_state_covariance=np.diag([10, 1]),  # Initial uncertainty
        transition_matrices=np.array([[1, 1], [0, 1]]),  # State transition
        observation_matrices=np.array([[1]]),  # Observation equation
        transition_covariance=np.diag([0.1, 0.1]),  # Process noise
        observation_covariance=np.diag([0.5])  # Measurement noise
    )
    
    # Apply filter
    kf.update(np.log(df[price_col]))  # Use log prices for better scaling
    # Extract estimates
    fair_values = np.exp(kf.state_mean[:, 0])  # Exponentiate to get actual values
    return pd.Series(fair_values, index=df.index)

# =============================
# 4. Machine Learning Residual Model
# =============================
def train_residual_model(df, fair_values_col='Fair_Value'):
    """
    Train LightGBM model to predict residuals (market price - fair value)
    
    Args:
        df: DataFrame with prices and fair values
        fair_values_col: Column name containing fair values
        
    Returns:
        Trained LightGBM model
    """
    # Calculate residuals
    df['Residual'] = df['Close'] - df[fair_values_col]
    
    # Feature engineering
    df['Lag1_Residual'] = df['Residual'].shift(1)
    df['Lag5_Residual'] = df['Residual'].shift(5)
    df['Lag10_Residual'] = df['Residual'].shift(10)
    df['MA5_Residual'] = df['Residual'].rolling(window=5).mean()
    df['MA20_Residual'] = df['Residual'].rolling(window=20).mean()
    df['Price_to_Fair_Ratio'] = df['Close'] / df['Fair_Value']  # Placeholder for combined fair value
    
    # Drop NaN values from shifting operations
    df = df.dropna()
    
    # Prepare features and target
    features = ['Lag1_Residual', 'Lag5_Residual', 'Lag10_Residual',
                'MA5_Residual', 'MA20_Residual', 'Price_to_Fair_Ratio',
                'Return', 'Volatility']  # Add more features as needed
    X = df[features]
    y = df['Residual']
    
    # Train-test split (time-based split recommended for time series)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Initialize and train LightGBM model
    lgb_model = LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1)
    lgb_model.fit(X_train, y_train)
    
    # Calculate predictions and metrics
    train_pred = lgb_model.predict(X_train)
    test_pred = lgb_model.predict(X_test)
    mse = mean_squared_error(y_test, test_pred)
    rmse = np.sqrt(mse)
    
    print(f"Residual Model RMSE: {rmse:.2f}")
    
    return lgb_model

# =============================
# 5. Ensembling Logic Module
# =============================
def ensemble_models(df, ddm_values, earnings_values, cape_ratios, kalman_values, lgb_model):
    """
    Combine multiple models using weighted averaging and calculate uncertainty bands
    
    Args:
        df: Original DataFrame
        ddm_values: DDM fair values
        earnings_values: Earnings-based fair values
        cape_ratios: CAPE ratios (inverse for valuation)
        kalman_values: Kalman filter estimates
        lgb_model: Trained residual model
        
    Returns:
        DataFrame with combined fair value and uncertainty bands
    """
    # Calculate residuals from each model
    df['DDM_Residual'] = df['Close'] - ddm_values
    df['Earnings_Residual'] = df['Close'] - earnings_values
    df['CAPE_Residual'] = df['Close'] - (1 / cape_ratios)  # Invert CAPE for valuation
    df['Kalman_Residual'] = df['Close'] - kalman_values
    
    # Get residual predictions from ML model
    df['ML_Residual_Pred'] = lgb_model.predict(df[['Lag1_Residual', 'Lag5_Residual', 
                                                    'Lag10_Residual', 'MA5_Residual', 
                                                    'MA20_Residual', 'Price_to_Fair_Ratio',
                                                    'Return', 'Volatility']])
    
    # Calculate weighted average fair value (example weights)
    weights = {'DDM': 0.25, 'Earnings': 0.25, 'CAPE': 0.2, 'Kalman': 0.15, 'ML': 0.15}
    df['Weighted_Fair_Value'] = (
        weights['DDM'] * ddm_values +
        weights['Earnings'] * earnings_values +
        weights['CAPE'] * (1 / cape_ratios) +  # Invert CAPE
        weights['Kalman'] * kalman_values +
        weights['ML'] * (df['Close'] - df['ML_Residual_Pred'])  # ML adjustment
    )
    
    # Calculate uncertainty bands (example: std of residuals)
    df['Uncertainty_Band'] = (
        np.sqrt(weights['DDM']**2 * df['DDM_Residual']**2 +
                weights['Earnings']**2 * df['Earnings_Residual']**2 +
                weights['CAPE']**2 * df['CAPE_Residual']**2 +
                weights['Kalman']**2 * df['Kalman_Residual']**2 +
                weights['ML']**2 * df['ML_Residual_Pred']**2)
    )
    
    return df[['Close', 'Weighted_Fair_Value', 'Uncertainty_Band']]

# =============================
# 6. Trading/Backtest Wrapper
# =============================
def backtest_strategy(df, fair_value_col='Weighted_Fair_Value', 
                      risk_limit=0.02, position_size=0.1):
    """
    Simple backtest strategy with risk management
    
    Args:
        df: DataFrame with prices and fair values
        fair_value_col: Column name containing fair values
        risk_limit: Maximum position size as % of portfolio
        position_size: Initial position size
        
    Returns:
        Performance metrics and trade log
    """
    # Initialize portfolio
    portfolio = 1.0  # Start with $1
    position = 0.0
    trade_log = []
    
    for i in range(1, len(df)):
        current_price = df['Close'].iloc[i]
        fair_value = df[fair_value_col].iloc[i]
        
        # Calculate deviation
        deviation = (current_price - fair_value) / fair_value
        
        # Trading logic with risk management
        if deviation < -risk_limit:  # Price is 2% below fair value
            # Calculate position size based on risk limit
            position_size_adjusted = min(position_size, risk_limit / abs(deviation))
            # Buy shares
            shares_to_buy = position_size_adjusted
            cost = shares_to_buy * current_price
            if portfolio >= cost:
                position += shares_to_buy
                portfolio -= cost
                trade_log.append({
                    'date': df.index[i],
                    'action': 'BUY',
                    'price': current_price,
                    'shares': shares_to_buy,
                    'portfolio': portfolio,
                    'position': position
                })
        elif deviation > risk_limit:  # Price is 2% above fair value
            # Calculate position size based on risk limit
            position_size_adjusted = min(position_size, risk_limit / abs(deviation))
            # Sell shares
            shares_to_sell = position_size_adjusted
            if position >= shares_to_sell:
                proceeds = shares_to_sell * current_price
                position -= shares_to_sell
                portfolio += proceeds
                trade_log.append({
                    'date': df.index[i],
                    'action': 'SELL',
                    'price': current_price,
                    'shares': shares_to_sell,
                    'portfolio': portfolio,
                    'position': position
                })
        else:  # Within risk limits, hold position
            trade_log.append({
                'date': df.index[i],
                'action': 'HOLD',
                'price': current_price,
                'shares': 0,
                'portfolio': portfolio,
                'position': position
            })
    
    # Calculate final returns
    final_return = (portfolio / 1.0) - 1  # Initial portfolio was $1
    total_trades = len([t for t in trade_log if t['action'] != 'HOLD'])
    win_rate = sum(1 for t in trade_log if t['action'] in ['BUY', 'SELL'] and 
                  (t['action'] == 'BUY' and df['Close'].iloc[i] > fair_value or
                   t['action'] == 'SELL' and df['Close'].iloc[i] < fair_value)) / total_trades if total_trades > 0 else 0
    
    return {
        'final_portfolio': portfolio,
        'final_return': final_return,
        'trade_log': trade_log,
        'win_rate': win_rate,
        'total_trades': total_trades
    }

# =============================
# 7. Main Execution
# =============================
if __name__ == "__main__":
    # Load data
    df = load_data(ticker='SPX', csv_path='proprietary_data.csv')  # Replace with actual path
    
    # Calculate fair values from multiple models
    ddm_values = calculate_ddm(df)
    earnings_values = calculate_earnings_model(df)
    cape_ratios = calculate_cape(df)
    kalman_values = kalman_filter_estimator(df)
    
    # Train residual model
    lgb_model = train_residual_model(df)
    
    # Combine models
    combined_df = ensemble_models(df, ddm_values, earnings_values, cape_ratios, kalman_values, lgb_model)
    
    # Run backtest
    results = backtest_strategy(combined_df)
    
    # Plot results
    plt.figure(figsize=(12, 6))
    plt.plot(df['Close'], label='Market Price')
    plt.plot(combined_df['Weighted_Fair_Value'], label='Fair Value')
    plt.fill_between(combined_df.index, 
                     combined_df['Weighted_Fair_Value'] - combined_df['Uncertainty_Band'],
                     combined_df['Weighted_Fair_Value'] + combined_df['Uncertainty_Band'],
                     color='gray', alpha=0.3, label='Uncertainty Band')
   # Using list comprehensions
    trade_dates = [t['date'] for t in results['trade_log'] if t['action'] != 'HOLD']
    trade_prices = [combined_df['Close'][combined_df.index.get_loc(d)] for d in trade_dates]

    plt.scatter(trade_dates, trade_prices, color='red', label='Trades')
    plt.legend()
    plt.title('Fair Value Estimation and Trading Strategy')
    plt.show()
    
    # Print backtest results
    print(f"Final Portfolio Value: ${results['final_portfolio']:.2f}")
    print(f"Final Return: {results['final_return']:.2%}")
    print(f"Win Rate: {results['win_rate']:.2%} ({results['total_trades']} trades)")
    
    # Optional: Save results to CSV
    results_df = pd.DataFrame(results['trade_log'])
    results_df.to_csv('backtest_results.csv', index=False)
    print("Trade log saved to 'backtest_results.csv'")
    
    # Optional: Display trade summary
    print("\nTrade Summary:")
    print(f"Total Trades: {results['total_trades']}")
    print(f"Average Position Size: {results['final_portfolio'] / results['total_trades']:.2f}")
    print(f"Largest Win: ${max(t['portfolio'] for t in results['trade_log'] if t['action'] != 'HOLD')}")
    print(f"Largest Loss: ${min(t['portfolio'] for t in results['trade_log'] if t['action'] != 'HOLD')}")
    
    # Optional: Plot equity curve
    plt.figure(figsize=(12, 4))
    equity_curve = [1.0] + [t['portfolio'] for t in results['trade_log']]
    plt.plot(df.index, equity_curve, label='Portfolio Value')
    plt.title('Portfolio Equity Curve')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Optional: Save results to CSV
    results_df = pd.DataFrame(results['trade_log'])
    results_df.to_csv('backtest_results.csv', index=False)
    print("Trade log saved to 'backtest_results.csv'")


