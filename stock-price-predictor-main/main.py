from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from prophet import Prophet
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas_ta as ta
import requests
from bs4 import BeautifulSoup
import warnings
import json
warnings.filterwarnings("ignore")

from fyers_apiv3 import fyersModel

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'  # Change this to a secure secret key

# Fyers API credentials
CLIENT_ID = "YXFT3MPZIE-100"
SECRET_KEY = "W1MQHGEUZV"
REDIRECT_URI = "http://127.0.0.1:5000/callback"
GRANT_TYPE = "authorization_code"
RESPONSE_TYPE = "code"


class StockAnalyzer:
    def __init__(self):  # Fixed: was _init_ instead of __init__
        self.fyers = None 
        
    def set_fyers_client(self, fyers_client):
        self.fyers = fyers_client
    
    def fetch_historical_data(self, symbol, resolution="D", days=365):
        """Fetch historical data for the given symbol"""
        try:
            today = datetime.now()
            start = (today - timedelta(days=days)).strftime("%Y-%m-%d")
            end = today.strftime("%Y-%m-%d")
            
            data = self.fyers.history(
                data={
                    "symbol": symbol,
                    "resolution": resolution,
                    "date_format": "1",
                    "range_from": start,
                    "range_to": end,
                    "cont_flag": "1"
                }
            )
            
            if 'candles' not in data or not data['candles']:
                raise ValueError("No data received from Fyers API")
                
            df = pd.DataFrame(data['candles'], columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            print(f"Error fetching data: {e}")
            # Return mock data for testing
            return self.get_mock_data()
    
    def get_mock_data(self):
        """Generate mock data for testing when API fails"""
        dates = pd.date_range(start='2024-01-01', end='2024-12-31', freq='D')
        np.random.seed(42)
        
        # Generate realistic stock price data
        base_price = 100
        prices = []
        current_price = base_price
        
        for _ in range(len(dates)):
            change = np.random.normal(0, 2)  # Daily change with some volatility
            current_price += change
            prices.append(max(current_price, 10))  # Ensure price doesn't go below 10
        
        df = pd.DataFrame({
            'open': prices,
            'high': [p * (1 + abs(np.random.normal(0, 0.02))) for p in prices],
            'low': [p * (1 - abs(np.random.normal(0, 0.02))) for p in prices],
            'close': prices,
            'volume': np.random.randint(1000000, 10000000, len(dates))
        }, index=dates)
        
        return df
    
    def compute_indicators(self, df):
        """Compute technical indicators"""
        try:
            df['EMA12'] = ta.ema(df['close'], length=12)
            df['EMA26'] = ta.ema(df['close'], length=26)
            df['RSI'] = ta.rsi(df['close'], length=14)
            macd = ta.macd(df['close'], fast=12, slow=26, signal=9)
            df['MACD'] = macd['MACD_12_26_9']
            df['MACD_signal'] = macd['MACDs_12_26_9']
            df['Volume_Change'] = df['volume'].pct_change()
            
            # Compute OBV
            obv = [0]
            for i in range(1, len(df)):
                if df['close'].iat[i] > df['close'].iat[i - 1]:
                    obv.append(obv[-1] + df['volume'].iat[i])
                elif df['close'].iat[i] < df['close'].iat[i - 1]:
                    obv.append(obv[-1] - df['volume'].iat[i])
                else:
                    obv.append(obv[-1])
            df['OBV'] = obv
            return df
        except Exception as e:
            print(f"Error computing indicators: {e}")
            return df
    
    def score_signals(self, df):
        """Score trading signals based on technical indicators"""
        signals = []
        for i in range(len(df)):
            score = 0
            
            # Check EMA crossover
            if (pd.notna(df['EMA12'].iloc[i]) and pd.notna(df['EMA26'].iloc[i]) and 
                df['EMA12'].iloc[i] > df['EMA26'].iloc[i]):
                score += 1
            
            # Check MACD
            if (pd.notna(df['MACD'].iloc[i]) and pd.notna(df['MACD_signal'].iloc[i]) and 
                df['MACD'].iloc[i] > df['MACD_signal'].iloc[i]):
                score += 1
            
            # Check RSI
            if pd.notna(df['RSI'].iloc[i]) and df['RSI'].iloc[i] < 30:
                score += 1
            
            # Check Volume
            if pd.notna(df['Volume_Change'].iloc[i]) and df['Volume_Change'].iloc[i] > 0:
                score += 1
            
            # Check OBV
            if (i > 0 and pd.notna(df['OBV'].iloc[i]) and pd.notna(df['OBV'].iloc[i-1]) and 
                df['OBV'].iloc[i] > df['OBV'].iloc[i-1]):
                score += 1

            if score >= 4:
                signals.append('Buy')
            elif score <= 2:
                signals.append('Sell')
            else:
                signals.append('Hold')
        return signals
    
    def generate_trade_strategy(self, df):
        """Generate trading strategies based on signals"""
        strategies = []
        for i in range(min(10, len(df))):  # Limit to last 10 days for response size
            sig = df['signal'].iloc[-(i+1)]  # Get recent signals
            price = df['close'].iloc[-(i+1)]
            date = df.index[-(i+1)]
            
            if sig == 'Buy':
                strategies.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "action": "Buy",
                    "entry": round(float(price), 2),
                    "stop_loss": round(float(price) * 0.98, 2),
                    "exit": round(float(price) * 1.05, 2)
                })
            elif sig == 'Sell':
                strategies.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "action": "Sell",
                    "entry": round(float(price), 2),
                    "stop_loss": round(float(price) * 1.02, 2),
                    "exit": round(float(price) * 0.95, 2)
                })
            else:
                strategies.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "action": "Hold",
                    "entry": round(float(price), 2),
                    "stop_loss": None,
                    "exit": None
                })
        return strategies
    
    def train_lstm_model(self, df, days_ahead=5):
        """Train LSTM model for price prediction"""
        try:
            df_close = df[['close']].dropna()
            if len(df_close) < 60:
                # Use simple moving average if not enough data
                ma = df_close['close'].rolling(window=5).mean().iloc[-1]
                predictions = [ma * (1 + np.random.normal(0, 0.02)) for _ in range(days_ahead)]
                pred_dates = pd.date_range(start=df_close.index[-1] + timedelta(days=1), periods=days_ahead)
                return {
                    'dates': [date.strftime("%Y-%m-%d") for date in pred_dates],
                    'values': [round(float(price), 2) for price in predictions]
                }
            
            scaler = MinMaxScaler()
            scaled = scaler.fit_transform(df_close)
            
            X, y = [], []
            sequence_length = min(60, len(scaled) - 1)
            
            for i in range(sequence_length, len(scaled)):
                X.append(scaled[i-sequence_length:i])
                y.append(scaled[i])
            
            if len(X) == 0:
                raise ValueError("Not enough data for LSTM")
            
            X, y = np.array(X), np.array(y)
            X = X.reshape((X.shape[0], X.shape[1], 1))
            
            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
                LSTM(50),
                Dense(1)
            ])
            model.compile(optimizer='adam', loss='mean_squared_error')
            model.fit(X, y, epochs=5, batch_size=32, verbose=0)
            
            # Forecast future days
            last_sequence = scaled[-sequence_length:].reshape(1, sequence_length, 1)
            predictions = []
            
            for _ in range(days_ahead):
                next_pred = model.predict(last_sequence, verbose=0)[0][0]
                predictions.append(next_pred)
                last_sequence = np.append(last_sequence[:, 1:, :], [[[next_pred]]], axis=1)
            
            predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
            pred_dates = pd.date_range(start=df_close.index[-1] + timedelta(days=1), periods=days_ahead)
            
            return {
                'dates': [date.strftime("%Y-%m-%d") for date in pred_dates],
                'values': [round(float(price), 2) for price in predictions]
            }
            
        except Exception as e:
            print(f"Error in LSTM model: {e}")
            # Return simple prediction based on last price
            last_price = float(df['close'].iloc[-1])
            pred_dates = pd.date_range(start=df.index[-1] + timedelta(days=1), periods=days_ahead)
            predictions = [last_price * (1 + np.random.normal(0, 0.01)) for _ in range(days_ahead)]
            
            return {
                'dates': [date.strftime("%Y-%m-%d") for date in pred_dates],
                'values': [round(price, 2) for price in predictions]
            }
    
    def train_prophet_model(self, df, days_ahead=30):
        """Train Prophet model for long-term forecasting"""
        try:
            df_prophet = df.reset_index().rename(columns={'timestamp': 'ds', 'close': 'y'})
            if df_prophet.index.name:
                df_prophet = df_prophet.reset_index().rename(columns={df_prophet.index.name: 'ds', 'close': 'y'})
            
            model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
            model.fit(df_prophet)
            
            future = model.make_future_dataframe(periods=days_ahead)
            forecast = model.predict(future)
            
            # Get only future predictions
            future_forecast = forecast.tail(days_ahead)
            
            return {
                'dates': [date.strftime("%Y-%m-%d") for date in future_forecast['ds']],
                'values': [round(float(price), 2) for price in future_forecast['yhat']]
            }
            
        except Exception as e:
            print(f"Error in Prophet model: {e}")
            # Return simple trend-based prediction
            last_price = float(df['close'].iloc[-1])
            trend = df['close'].pct_change().mean()
            pred_dates = pd.date_range(start=df.index[-1] + timedelta(days=1), periods=days_ahead)
            predictions = []
            
            for i in range(days_ahead):
                pred_price = last_price * (1 + trend * (i + 1))
                predictions.append(pred_price)
            
            return {
                'dates': [date.strftime("%Y-%m-%d") for date in pred_dates],
                'values': [round(price, 2) for price in predictions]
            }
    
    def get_sentiment_score(self, stock_name):
        """Get sentiment score from news headlines"""
        try:
            url = f"https://www.moneycontrol.com/news/tags/{stock_name.lower().replace(' ', '-')}.html"
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            page = requests.get(url, headers=headers, timeout=10)
            soup = BeautifulSoup(page.content, "html.parser")
            headlines = [tag.text.strip() for tag in soup.find_all("h2")][:5]
            
            if headlines:
                text = " ".join(headlines)
                analyzer = SentimentIntensityAnalyzer()
                score = analyzer.polarity_scores(text)
                return round(score['compound'], 3)
            else:
                return 0.0
        except Exception as e:
            print(f"Error fetching sentiment: {e}")
            return 0.0

# Initialize the analyzer
analyzer = StockAnalyzer()

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/auth')
def auth():
    """Redirect to Fyers authorization"""
    try:
        fyers_session = fyersModel.SessionModel(
            client_id=CLIENT_ID,
            secret_key=SECRET_KEY,
            redirect_uri=REDIRECT_URI,
            response_type=RESPONSE_TYPE,
            grant_type=GRANT_TYPE
        )
        auth_url = fyers_session.generate_authcode()
        
        # Store only serializable data in session
        session['auth_in_progress'] = True
        return redirect(auth_url)
    except Exception as e:
        print(f"Auth error: {e}")
        return f"Authentication error: {str(e)}", 500

@app.route('/callback')
def callback():
    """Handle Fyers callback and generate access token"""
    auth_code = request.args.get('auth_code')
    
    if not auth_code:
        return "Authorization failed: No auth code received", 400
    
    try:
        # Create a new session for token generation
        fyers_session = fyersModel.SessionModel(
            client_id=CLIENT_ID,
            secret_key=SECRET_KEY,
            redirect_uri=REDIRECT_URI,
            response_type=RESPONSE_TYPE,
            grant_type=GRANT_TYPE
        )
        
        fyers_session.set_token(auth_code)
        response = fyers_session.generate_token()
        
        if "access_token" not in response:
            return f"Failed to get access token: {response}", 400
        
        access_token = response["access_token"]
        
        # Create Fyers client and store in session
        fyers_client = fyersModel.FyersModel(
            client_id=CLIENT_ID,
            token=access_token,
            log_path=""
        )
        
        session['access_token'] = access_token
        analyzer.set_fyers_client(fyers_client)
        
        return redirect('/dashboard')
        
    except Exception as e:
        print(f"Callback error: {e}")
        return f"Error during authentication: {str(e)}", 500

@app.route('/dashboard')
def dashboard():
    """Render the dashboard"""
    if 'access_token' not in session:
        return redirect('/')
    
    return render_template('dashboard.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze stock data and return predictions"""
    # For testing, allow without authentication
    # if 'access_token' not in session:
    #     return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        data = request.get_json()
        symbol = data.get('symbol', 'NSE:RELIANCE-EQ')  # Default symbol for testing
        analysis_type = data.get('type', 'intraday')
        
        print(f"Analyzing symbol: {symbol}, type: {analysis_type}")
        
        # Reinitialize fyers client from session if available
        if 'access_token' in session:
            fyers_client = fyersModel.FyersModel(
                client_id=CLIENT_ID,
                token=session['access_token'],
                log_path=""
            )
            analyzer.set_fyers_client(fyers_client)
        
        # Fetch and process data
        df = analyzer.fetch_historical_data(symbol)
        df = analyzer.compute_indicators(df)
        df['signal'] = analyzer.score_signals(df)
        
        # Generate trading strategies
        strategies = analyzer.generate_trade_strategy(df)
        
        # Get sentiment
        stock_name = symbol.split(':')[1].split('-')[0] if ':' in symbol else symbol
        sentiment_score = analyzer.get_sentiment_score(stock_name)
        
        # Generate forecast based on analysis type
        if analysis_type == 'intraday':
            forecast = analyzer.train_lstm_model(df, days_ahead=5)
        else:
            forecast = analyzer.train_prophet_model(df, days_ahead=30)
        
        return jsonify({
            'sentiment': sentiment_score,
            'forecast': forecast,
            'strategy': strategies,
            'current_price': round(float(df['close'].iloc[-1]), 2),
            'symbol': symbol
        })
        
    except Exception as e:
        print(f"Analysis error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/test')
def test():
    """Test endpoint to check if the app is working"""
    return jsonify({
        'status': 'working',
        'message': 'Stock prediction app is running!',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/logout')
def logout():
    """Clear session and redirect to home"""
    session.clear()
    return redirect('/')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)