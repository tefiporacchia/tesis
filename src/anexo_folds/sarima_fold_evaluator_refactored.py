#!/usr/bin/env python3
"""
SARIMA Fold Evaluator - Refactored using BaseFoldEvaluator
Shows how different models can share the same fold architecture
"""

import pandas as pd
import numpy as np
import warnings
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.sarima_core import SARIMACore
from base_fold_evaluator import BaseFoldEvaluator
warnings.filterwarnings('ignore')


class SARIMAFoldEvaluatorRefactored(BaseFoldEvaluator):
    """
    SARIMA Fold Evaluator using shared base functionality
    Only ~30 lines vs 400+ lines in original!
    """
    
    def __init__(self, data_path='../../data/CABA_INTERPOLATED.csv',
                 order=(1, 1, 1), seasonal_order=(2, 1, 1, 52)):
        self.order = order
        self.seasonal_order = seasonal_order
        
        # Initialize base evaluator
        super().__init__(data_path)
        
        print(f"SARIMA Fold Evaluator inicializado:")
        print(f"  - Orden: {order}")
        print(f"  - Orden estacional: {seasonal_order}")
    
    def entrenar_modelo(self, fold):
        """Train SARIMA model on fold data"""
        print(f"  - Entrenando SARIMA{self.order}{self.seasonal_order}...")
        
        # Create and fit SARIMA model using SARIMACore
        modelo = SARIMACore.create_model(
            fold['train_data'], self.order, self.seasonal_order
        )
        modelo_fitted = SARIMACore.fit_model(modelo, maxiter=200)
        print(f"  - Modelo entrenado exitosamente")
        
        return modelo_fitted
    
    def predecir_modelo(self, modelo_fitted, fold):
        """Generate predictions using fitted SARIMA model"""
        print(f"  - Generando predicciones...")
        
        # Forecast for validation period
        predictions = modelo_fitted.forecast(steps=len(fold['val_data']))
        
        return predictions.values



if __name__ == "__main__":
    evaluator = SARIMAFoldEvaluatorRefactored(
        order=(1, 1, 1),
        seasonal_order=(2, 1, 1, 52)
    )
    
    # Configuración: 2 folds de 50 años con solapamiento prediciendo 15 años
    resultados = evaluator.evaluar_folds(
        training_years=50,
        validation_years=15,
        overlapping=True    # Step = 25 years (50% overlap) -> genera ~2 folds
    )
    
    # Save with SARIMA-specific information
    model_info = {
        'Modelo': f'SARIMA{evaluator.order}{evaluator.seasonal_order}',
        'Orden': str(evaluator.order),
        'Orden_estacional': str(evaluator.seasonal_order)
    }
    evaluator.guardar_resultados('results/sarima_refactored_results.txt', model_info=model_info)
