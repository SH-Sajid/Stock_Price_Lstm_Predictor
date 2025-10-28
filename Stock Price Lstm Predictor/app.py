import gradio as gr
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

import utils.transport
import utils.session
# Load model and scaler
model = load_model("lstm_model.keras")
scaler = joblib.load("scaler.pkl")

time_step = 30  

def predict_next_price(input_prices):
    """
    input_prices: comma-separated string of previous prices, e.g., "2086,2089,2088,..."
    """
    try:
        data = np.array([float(x) for x in input_prices.split(",")]).reshape(-1, 1)
        data_scaled = scaler.transform(data)
        X_input = data_scaled[-time_step:].reshape(1, time_step, 1)
        pred_scaled = model.predict(X_input, verbose=0)
        pred = scaler.inverse_transform(pred_scaled)
        return float(pred[0][0])
    except Exception as e:
        return str(e)

iface = gr.Interface(
    fn=predict_next_price,
    inputs=gr.Textbox(lines=2, placeholder="Enter comma-separated prices..."),
    outputs="number",
    title="Stock Price LSTM Predictor",
    description="Predict the next stock price using the trained LSTM model"
)

iface.launch()
