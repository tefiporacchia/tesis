#!/usr/bin/env python3
"""
Promedio Movil Fold Evaluator - Refactored using BaseFoldEvaluator + PromedioMovilCore
Now follows same pattern as LSTM and Prophet: Evaluator + Core separation
Clean separation: evaluation logic vs model calculations
"""

import pandas as pd
import numpy as np

from src.models.promedio_movil_core import PromedioMovilCore
from src.evaluators.base_fold_evaluator import BaseFoldEvaluator
from src.utils.paths import get_results_path


class PromedioMovilFoldEvaluatorRefactored(BaseFoldEvaluator):
    """
    Promedio Movil Fold Evaluator using PromedioMovilCore
    Clean separation: evaluation logic vs model calculations
    No code duplication - uses shared PromedioMovilCore components
    """
    
    def __init__(self, data_path=None, ventana_estacional=52):

        self.ventana_estacional = ventana_estacional
        
        super().__init__(data_path)
        
        print(f"Promedio Movil Fold Evaluator inicializado:")
        print(f"  - Ventana estacional: {ventana_estacional} semanas ({ventana_estacional//52:.1f} años)")
        print(f"  - Usando PromedioMovilCore (arquitectura consistente)")
    
    def entrenar_modelo(self, fold):
        """Train Promedio Movil model on fold data using PromedioMovilCore"""
        print(f"  - Calculando promedios estacionales y tendencia...")
        
        modelo_info = PromedioMovilCore.entrenar_modelo_completo(fold['train_data'])
        
        print(f"  - Tendencia anual: {modelo_info['tendencia']:.6f}°C/año")
        print(f"  - Período entrenamiento: {fold['train_data'].index.min().year}-{fold['train_data'].index.max().year}")
        
        return modelo_info
    
    def predecir_modelo(self, modelo_info, fold):
        """Generate predictions using PromedioMovilCore"""
        print(f"  - Generando predicciones estacionales...")
        
        predicciones = PromedioMovilCore.predecir_semanas(
            fold['val_data'].index,
            modelo_info['estacionalidad'],
            modelo_info['tendencia'],
            modelo_info['training_data'],
            modelo_info['backup_mean']
        )
        
        return predicciones


if __name__ == "__main__":
    evaluator = PromedioMovilFoldEvaluatorRefactored()
    

    resultados = evaluator.evaluar_folds(
        training_years=50,  
        validation_years=15,
        overlapping=True    # Step = 25 years (50% overlap)
    )
    
   
    filename = get_results_path('promedio_movil', 'promedio_movil_core_results.txt')
    
    model_info = {
        'Modelo': 'Promedio Móvil con Tendencia (PromedioMovilCore)',
        'Tipo': 'Estacionalidad semanal + Tendencia anual',
        'Ventana_estacional': f'{evaluator.ventana_estacional} semanas',
        'Componentes': 'Promedio estacional + Ajuste de tendencia',
        'Arquitectura': 'BaseFoldEvaluator + PromedioMovilCore'
    }
    evaluator.guardar_resultados(str(filename), model_info=model_info)
