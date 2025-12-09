#!/usr/bin/env python3
"""
Prophet Fold Evaluator Refactored - usando ProphetCore
"""

import time
import numpy as np

from src.models.prophet_core import ProphetCore
from src.evaluators.base_fold_evaluator import BaseFoldEvaluator
from src.utils.paths import get_results_path


class ProphetFoldEvaluatorRefactored(BaseFoldEvaluator):
    """
    Prophet Fold Evaluator using ProphetCore for shared functionality
    """
    
    def __init__(self, changepoint_prior_scale=0.05, 
                 data_path=None):
        """
        Initialize Prophet fold evaluator
        
        Args:
            changepoint_prior_scale: Trend flexibility (0.001-0.5)
            data_path: Path to temperature data
        """
        self.changepoint_prior_scale = changepoint_prior_scale
        
        # Initialize base evaluator
        super().__init__(data_path)
        
        print(f"Prophet Fold Evaluator inicializado:")
        print(f"  - Changepoint prior scale: {changepoint_prior_scale}")
    
    def entrenar_modelo(self, fold):
        """Train Prophet model on fold data using ProphetCore"""
        print(f"  - Entrenando Prophet (CPS={self.changepoint_prior_scale})...")
        
        # Prepare data using ProphetCore
        train_data = ProphetCore.prepare_data(fold['train_data'])
        
        # Create model using ProphetCore  
        model = ProphetCore.create_model(
            changepoint_prior_scale=self.changepoint_prior_scale
        )
        
        start_time = time.time()
        model.fit(train_data)
        training_time = time.time() - start_time
        
        print(f"  - Entrenado en {training_time:.1f}s")
        
        return model
    
    def predecir_modelo(self, modelo, fold):
        """Generate predictions using trained Prophet model"""
        # Predict validation period length
        periods = len(fold['val_data'])
        
        # Create future dataframe and predict
        future = modelo.make_future_dataframe(periods=periods, freq='W')
        forecast = modelo.predict(future)
        
        # Return only prediction period (not history)
        predictions = forecast['yhat'].iloc[-periods:].values
        
        return predictions


if __name__ == "__main__":
    print("🚀 Probando Prophet Fold Evaluator Refactorizado")
    
    # Test with more flexible changepoint prior scale
    evaluator = ProphetFoldEvaluatorRefactored(
        changepoint_prior_scale=0.05  # Más flexible - comparar con 0.01
    )
    
    # Test múltiples folds solapados (30 años entrenamiento, 15 validación)
    print("Ejecutando folds solapados (30 años entrenamiento + 15 validación)...")
    resultados = evaluator.evaluar_folds(
        training_years=30,
        validation_years=15, 
        overlapping=True
    )
    
    print(f"✅ Test completado! {len(resultados)} fold(s) evaluado(s)")
    if resultados:
        print(f"MAE: {resultados[0]['mae']:.2f}°C")
        print("🎉 Prophet Fold Evaluator funcionando!")
    
    # Save results with model info
    if resultados:
        filename = get_results_path('prophet', 'prophet_refactored_results.txt')
        
        evaluator.guardar_resultados(
            str(filename),
            model_info={
                'model_type': 'Prophet',
                'changepoint_prior_scale': evaluator.changepoint_prior_scale,
                'seasonality_prior_scale': 0.05,
                'yearly_seasonality': True,
                'weekly_seasonality': False,
                'daily_seasonality': False
            }
        )
