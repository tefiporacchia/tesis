#!/usr/bin/env python3
"""
LSTM Fold Evaluator - Refactored using BaseFoldEvaluator
Example of how much code can be shared across models
"""

import time
import numpy as np
import sys
import os

# Add parent directory to path FIRST
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.lstm_core import LSTMCore
from base_fold_evaluator import BaseFoldEvaluator


class LSTMFoldEvaluatorRefactored(BaseFoldEvaluator):
    """
    LSTM Fold Evaluator using LSTMCore for model creation.
    Clean separation: evaluation logic vs model creation.
    No code duplication - uses shared LSTMCore components.
    """
    
    def __init__(self, data_path='../../data/CABA_INTERPOLATED.csv',
                 architecture='balanced', lookback_weeks=52, epochs=100,
                 batch_size=32, learning_rate=0.001, sequential_training=False):
        # Model configuration
        self.architecture = architecture
        self.lookback_weeks = lookback_weeks
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.sequential_training = sequential_training
        
        # Initialize base evaluator
        super().__init__(data_path)
        
        training_type = "SECUENCIAL" if sequential_training else "ALEATORIO"
        print(f"LSTM Fold Evaluator inicializado:")
        print(f"  - Arquitectura: {architecture}")
        print(f"  - Lookback: {lookback_weeks} semanas")
        print(f"  - Épocas: {epochs}")
        print(f"  - Entrenamiento: {training_type}")
    
    
    def entrenar_modelo(self, fold):
        """Train LSTM model on fold data using LSTMCore"""
        print(f"  - Entrenando LSTM {self.architecture}...")
        
        # Prepare sequences using LSTMCore
        X_train, y_train = LSTMCore.prepare_sequences(
            fold['train_data'].values,
            self.lookback_weeks,
            len(fold['val_data'])
        )
        
        if len(X_train) == 0:
            raise ValueError("No hay suficientes datos para secuencias")
        
        # Scale data using LSTMCore
        X_train_scaled, y_train_scaled, scaler = LSTMCore.scale_sequences(
            X_train, y_train, fit_scaler=True
        )
        
        # Create model using LSTMCore
        model = LSTMCore.create_model(
            architecture=self.architecture,
            lookback_weeks=self.lookback_weeks,
            prediction_weeks=len(fold['val_data']),
            learning_rate=self.learning_rate
        )
        
        start_time = time.time()
        
        # Check if we want sequential (chronological) training
        sequential_training = getattr(self, 'sequential_training', False)
        
        if sequential_training:
            print(f"  - Entrenamiento SECUENCIAL (cronológico)")
            model.fit(X_train_scaled, y_train_scaled,
                     epochs=self.epochs, batch_size=self.batch_size,
                     validation_split=0.0, verbose=0, shuffle=False)  # ← NO shuffle
        else:
            print(f"  - Entrenamiento ALEATORIO (mezclado)")
            model.fit(X_train_scaled, y_train_scaled,
                     epochs=self.epochs, batch_size=self.batch_size,
                     validation_split=0.0, verbose=0, shuffle=True)   # ← SÍ shuffle
        
        training_time = time.time() - start_time
        print(f"  - Entrenado en {training_time:.1f}s | Parámetros: {model.count_params():,}")
        
        return {'model': model, 'scaler': scaler}
    
    def predecir_modelo(self, modelo_info, fold):
        """Generate predictions using trained model"""
        model = modelo_info['model']
        scaler = modelo_info['scaler']
        
        # Use last weeks of training as input
        X_pred = fold['train_data'].values[-self.lookback_weeks:].reshape(1, self.lookback_weeks)
        
        # Create dummy y for scaling (we only need X scaled)
        dummy_y = np.zeros((1, len(fold['val_data'])))
        X_pred_scaled, _, _ = LSTMCore.scale_sequences(
            X_pred, dummy_y, scaler=scaler, fit_scaler=False
        )
        
        # Predict and denormalize
        pred_scaled = model.predict(X_pred_scaled, verbose=0)
        predictions = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
        
        return predictions[:len(fold['val_data'])]






