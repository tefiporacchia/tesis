import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from datetime import datetime
from .base_model import BaseModeloTemperatura
import os
import joblib

class RegresionLinealTemperatura(BaseModeloTemperatura):
    def __init__(self, data_path='data/CABA_INTERPOLATED.csv'):
        super().__init__(data_path)
        self.modelo = None
        self.score = None
        self.coeficiente = None
        self.intercepto = None
        self.modelo_path = os.path.join('modelos_guardados', 'regresion_lineal.pkl')
        self._intentar_cargar_modelo()
        
    def _intentar_cargar_modelo(self):
        if os.path.exists(self.modelo_path):
            try:
                data = joblib.load(self.modelo_path)
                self.modelo = data['modelo']
                self.score = data['score']
                self.coeficiente = data['coeficiente']
                self.intercepto = data['intercepto']
                self.entrenado = True
                print('Linear regression model loaded from disk.')
            except Exception as e:
                print(f'Could not load saved model: {e}')
                self.entrenado = False

   
    def _ensure_data_loaded(self):
        """Ensure data is loaded before proceeding with any operation"""
        if self.df is None:
            super().load_data()

    def train(self):
        if self.entrenado and self.modelo is not None:
            print("Linear regression model already trained and loaded from disk. Skipping retraining.")
            return
            
        self._ensure_data_loaded()
            
        X = self.df[['dias_desde_inicio']].values
        y = self.df['Temperature'].values
        
        train_size = int(len(X) * 0.8)
        
        X_train = X[:train_size]
        X_test = X[train_size:]
        y_train = y[:train_size]
        y_test = y[train_size:]
        
        print(f"Temporal split: {len(X_train)} training samples, {len(X_test)} test samples")
        print(f"Training period: {self.df.iloc[0]['fecha_dt'].date()} to {self.df.iloc[train_size-1]['fecha_dt'].date()}")
        print(f"Test period: {self.df.iloc[train_size]['fecha_dt'].date()} to {self.df.iloc[-1]['fecha_dt'].date()}")
        
        self.modelo = LinearRegression()
        self.modelo.fit(X_train, y_train)
        
        self.score = self.modelo.score(X_test, y_test)
        self.coeficiente = self.modelo.coef_[0]
        self.intercepto = self.modelo.intercept_
        
        self.entrenado = True
        print(f"Model trained - R²: {self.score:.4f}")
        print(f"Coefficient: {self.coeficiente:.6f}")
        print(f"Intercept: {self.intercepto:.4f}")
        
        os.makedirs('modelos_guardados', exist_ok=True)
        joblib.dump({
            'modelo': self.modelo,
            'score': self.score,
            'coeficiente': self.coeficiente,
            'intercepto': self.intercepto
        }, self.modelo_path)
        print('Linear regression model saved to disk.')
        
    def predict_temperature(self, dia, mes, año):
        if not self.entrenado:
            raise ValueError("Model must be trained first. Call train()")
            
        if not self.validate_prediction_date(dia, mes, año):
            raise ValueError("Date out of allowed range")
            
        fecha_objetivo = datetime(año, mes, dia)
        dias_desde_inicio = (fecha_objetivo - self.fecha_inicio).days
        
        features = np.array([[dias_desde_inicio]])
        temperatura_predicha = self.modelo.predict(features)[0]
        
        return temperatura_predicha, dias_desde_inicio
        
    def graficar(self):
        if not self.entrenado:
            raise ValueError("Model must be trained first. Call train()")

        self._ensure_data_loaded()

        plt.figure(figsize=(12, 6))
        
        plt.scatter(self.df['dias_desde_inicio'], self.df['Temperature'], 
                   alpha=0.3, s=1, label='Real data')
        
        X_trend = self.df[['dias_desde_inicio']].values
        y_pred = self.modelo.predict(X_trend)
        
        plt.plot(self.df['dias_desde_inicio'], y_pred, 
                color='red', linewidth=2, label='Regression line')
        
        train_size = int(len(self.df) * 0.8)
        plt.axvline(x=self.df.iloc[train_size]['dias_desde_inicio'], 
                   color='green', linestyle='--', alpha=0.7, 
                   label='Train/Test split')
        
        plt.xlabel('Days since dataset start')
        plt.ylabel('Temperature (°C)')
        plt.title('Linear Regression: Temperature vs Time (with temporal split)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
    def get_statistics(self):
        stats = super().get_statistics()
        stats.update({
            'R2': self.score,
            'coeficiente': self.coeficiente,
            'intercepto': self.intercepto
        })
        return stats 