#!/usr/bin/env python3
"""
LSTM Core - Shared functionality for LSTM models
Simple composition approach - easier to understand than Factory pattern
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler


class LSTMCore:
    
    
    @staticmethod
    def create_model(architecture='balanced', lookback_weeks=52, 
                    prediction_weeks=1, learning_rate=0.001):
        """
        Create LSTM model with specified architecture.
        
        Args:
            architecture (str): 'simple', 'balanced', or 'complex'
            lookback_weeks (int): Number of input weeks
            prediction_weeks (int): Number of output weeks  
            learning_rate (float): Learning rate for optimizer
            
        Returns:
            tensorflow.keras.Model: Compiled LSTM model
        """
        
        if architecture == 'simple':
            model = Sequential([
                LSTM(64, input_shape=(lookback_weeks, 1)),
                Dense(prediction_weeks)
            ])
            
        elif architecture == 'balanced':
            model = Sequential([
                LSTM(128, return_sequences=True, input_shape=(lookback_weeks, 1)),
                Dropout(0.2),
                LSTM(64, return_sequences=True),
                Dropout(0.2),
                LSTM(32),
                Dense(prediction_weeks)
            ])
            
        elif architecture == 'complex':
            model = Sequential([
                LSTM(256, return_sequences=True, input_shape=(lookback_weeks, 1)),
                Dropout(0.3),
                LSTM(128, return_sequences=True),
                Dropout(0.3),
                LSTM(64, return_sequences=True),
                Dropout(0.2),
                LSTM(32),
                Dense(prediction_weeks)
            ])
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        return model
    
    @staticmethod
    def prepare_sequences(data, lookback_weeks, prediction_weeks):
        """
        Prepare sequences for LSTM training/prediction.
        
        Args:
            data (numpy.array): Time series data
            lookback_weeks (int): Number of input weeks
            prediction_weeks (int): Number of output weeks
            
        Returns:
            tuple: (X, y) arrays for training
        """
        X, y = [], []
        
        for i in range(len(data) - lookback_weeks - prediction_weeks + 1):
            X.append(data[i:i + lookback_weeks])
            y.append(data[i + lookback_weeks:i + lookback_weeks + prediction_weeks])
        
        return np.array(X), np.array(y)
    
    @staticmethod
    def scale_sequences(X, y, scaler=None, fit_scaler=True):
        """
        Scale sequences for LSTM training.
        
        Args:
            X (numpy.array): Input sequences
            y (numpy.array): Output sequences  
            scaler (MinMaxScaler, optional): Existing scaler
            fit_scaler (bool): Whether to fit the scaler
            
        Returns:
            tuple: (X_scaled, y_scaled, scaler)
        """
        if scaler is None:
            scaler = MinMaxScaler()
        
        if fit_scaler:
            X_scaled = scaler.fit_transform(X.reshape(-1, 1)).reshape(X.shape)
        else:
            X_scaled = scaler.transform(X.reshape(-1, 1)).reshape(X.shape)
            
        y_scaled = scaler.transform(y.reshape(-1, 1)).reshape(y.shape)
        
        return X_scaled, y_scaled, scaler



