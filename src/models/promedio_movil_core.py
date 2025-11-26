#!/usr/bin/env python3
"""
Promedio Movil Core - Shared functionality for moving average models
Extracted from promedio_movil_fold_evaluator_refactored.py for consistency
"""

import pandas as pd
import numpy as np


class PromedioMovilCore:
    """
    Static methods for moving average calculations
    Follows same pattern as LSTMCore and ProphetCore
    """
    
    @staticmethod
    def calcular_estacionalidad_semanal(serie_weekly_train):
        """
        Calculate weekly seasonality from training data
        
        Args:
            serie_weekly_train: pandas Series with weekly temperature data
            
        Returns:
            dict: Weekly averages {week_number: average_temperature}
        """
        semanas = serie_weekly_train.index.isocalendar().week.astype(int)
        dfw = pd.DataFrame({'week': semanas.values, 'y': serie_weekly_train.values})
        estac = dfw.groupby('week')['y'].mean().to_dict()
        return estac
    
    @staticmethod
    def calcular_tendencia_anual(serie_weekly_train):
        """
        Calculate annual trend from training data
        
        Args:
            serie_weekly_train: pandas Series with weekly temperature data
            
        Returns:
            float: Annual trend slope (degrees per year)
        """
        años = serie_weekly_train.index.year
        dfy = pd.DataFrame({'year': años, 'y': serie_weekly_train.values})
        prom_anual = dfy.groupby('year')['y'].mean()
        
        if len(prom_anual) > 1:
            pendiente = np.polyfit(prom_anual.index.values, prom_anual.values, 1)[0]
        else:
            pendiente = 0.0
        return pendiente
    
    @staticmethod
    def predecir_semanas(fechas_idx, estac_semana, slope_anual, training_data, backup_mean):
        """
        Generate predictions for given date index using ORIGINAL formula
        
        Args:
            fechas_idx: pandas DatetimeIndex for prediction dates
            estac_semana: dict with weekly seasonality {week: temperature}
            slope_anual: float, annual trend slope
            training_data: pandas Series, used for trend calculation base
            backup_mean: float, fallback value if no seasonal data
            
        Returns:
            numpy.ndarray: Temperature predictions
        """
        preds = []
        
        # Calculate dataset parameters (from training data) - ORIGINAL FORMULA
        fecha_inicio = training_data.index.min()
        año_fin_dataset = training_data.index.max().year
        años_total_dataset = año_fin_dataset - fecha_inicio.year + 1
        
        for fecha in fechas_idx:
            # Weekly seasonality
            semana = fecha.isocalendar()[1]  # Get week number (1-52)
            base = estac_semana.get(semana, backup_mean)
            
            # Annual trend adjustment using ORIGINAL FORMULA
            años_futuros = fecha.year - año_fin_dataset
            años_ajuste_base = (años_total_dataset // 2) + años_futuros
            ajuste = slope_anual * años_ajuste_base
            
            preds.append(base + ajuste)
        
        return np.array(preds)
    
    @staticmethod
    def entrenar_modelo_completo(train_data):
        """
        Complete training process: calculate seasonality + trend
        
        Args:
            train_data: pandas Series with training data
            
        Returns:
            dict: Model components {
                'estacionalidad': dict,
                'tendencia': float, 
                'backup_mean': float
            }
        """
        estacionalidad = PromedioMovilCore.calcular_estacionalidad_semanal(train_data)
        tendencia = PromedioMovilCore.calcular_tendencia_anual(train_data)
        backup_mean = train_data.mean()
        
        return {
            'estacionalidad': estacionalidad,
            'tendencia': tendencia,
            'backup_mean': backup_mean,
            'training_data': train_data  # Needed for trend base year
        }
