"""
Temperature prediction models module
"""

from .regresion_lineal import RegresionLinealTemperatura
# from .promedio_movil import PromedioMovilTemperatura  # DEPRECATED - usar PromedioMovilCore + FoldEvaluator
# from .sarima import ModeloSARIMA  # Temporalmente comentado - archivo no existe
# from .prophet import ModeloProphet  # Temporalmente comentado
# from .lstm_evaluator import LSTMEvaluator  # Temporalmente comentado

__all__ = ['RegresionLinealTemperatura'] 