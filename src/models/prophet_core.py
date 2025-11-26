#!/usr/bin/env python3
"""
Prophet Core - Simple shared functionality for Prophet models
"""

import pandas as pd
import numpy as np
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')


class ProphetCore:
    
    @staticmethod
    def create_model(changepoint_prior_scale=0.05):
        return Prophet(
            yearly_seasonality=True,     # Fixed: True
            weekly_seasonality=False,    # Fixed: False  
            daily_seasonality=False,     # Fixed: False
            changepoint_prior_scale=changepoint_prior_scale,  # Variable: 0.001-0.5
            seasonality_prior_scale=0.05,  # Fixed: 0.05
            seasonality_mode='additive',   # Fixed for temperature
            growth='linear'                # Fixed for temperature
        )
    
    @staticmethod
    def prepare_data(series_data):
        """Convert pandas series to Prophet format (ds, y)"""
        return pd.DataFrame({
            'ds': series_data.index,
            'y': series_data.values
        })
    
    @staticmethod
    def fit_and_predict(model, train_data, periods):
        """Fit model and predict periods ahead"""
        # Fit
        model.fit(train_data)
        
        # Predict
        future = model.make_future_dataframe(periods=periods, freq='W')
        forecast = model.predict(future)
        
        # Return only predictions (not history)
        return forecast['yhat'].iloc[-periods:].values
