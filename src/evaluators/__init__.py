"""
Evaluators module for temporal cross-validation
"""

from .base_fold_evaluator import BaseFoldEvaluator

# Lazy imports to avoid dependency issues
__all__ = ['BaseFoldEvaluator']

def __getattr__(name):
    """Lazy import of evaluators to avoid loading all dependencies at once"""
    if name == 'LSTMFoldEvaluatorRefactored':
        from .lstm_fold_evaluator_refactored import LSTMFoldEvaluatorRefactored
        return LSTMFoldEvaluatorRefactored
    elif name == 'PromedioMovilFoldEvaluatorRefactored':
        from .promedio_movil_fold_evaluator_refactored import PromedioMovilFoldEvaluatorRefactored
        return PromedioMovilFoldEvaluatorRefactored
    elif name == 'ProphetFoldEvaluatorRefactored':
        from .prophet_fold_evaluator_refactored import ProphetFoldEvaluatorRefactored
        return ProphetFoldEvaluatorRefactored
    elif name == 'SarimaFoldEvaluatorRefactored':
        from .sarima_fold_evaluator_refactored import SarimaFoldEvaluatorRefactored
        return SarimaFoldEvaluatorRefactored
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

