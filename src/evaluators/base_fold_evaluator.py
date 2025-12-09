#!/usr/bin/env python3
"""
Base Fold Evaluator - Reusable temporal cross-validation framework
Shared functionality for LSTM, SARIMA, and Promedio Movil models
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional
import os
from pathlib import Path

from src.utils.paths import get_data_path


class BaseFoldEvaluator(ABC):
    """
    Abstract base class for temporal fold evaluation
    Provides common fold generation and metrics calculation
    """
    
    def __init__(self, data_path: Optional[str] = None):
        if data_path is None:
            # Use professional path resolution
            self.data_path = str(get_data_path())
        else:
            self.data_path = data_path
        self.serie_weekly = None
        self.resultados_folds = []
        self._load_data()
    
    def _load_data(self):
        """Load and prepare weekly data"""
        try:
            df = pd.read_csv(self.data_path)
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
            # Resample to weekly (interpolation handled at fold level)
            self.serie_weekly = df['Temperature'].resample('W').mean()
            
            print(f"Datos cargados:")
            print(f"  - Período: {self.serie_weekly.index[0].date()} a {self.serie_weekly.index[-1].date()}")
            print(f"  - Total semanas: {len(self.serie_weekly)}")
            
        except Exception as e:
            print(f"Error cargando datos: {e}")
            raise
    
    def generar_folds_temporales(self, training_years: int = 30, 
                                validation_years: int = 15, 
                                overlapping: bool = False) -> List[Dict]:
        """
        Generate temporal folds with flexible configuration
        
        Args:
            training_years: Years of data for training each fold
            validation_years: Years of data for validation each fold  
            overlapping: If True, uses overlapping folds (step = training_years/2)
                        If False, non-overlapping folds (step = training + validation)
        
        Returns:
            List of fold dictionaries
        """
        print(f"\n=== GENERANDO FOLDS TEMPORALES ===")
        print(f"Configuración:")
        print(f"  - Entrenamiento: {training_years} años")
        print(f"  - Validación: {validation_years} años")
        print(f"  - Solapamiento: {'Sí' if overlapping else 'No'}")
        
        # Convert to weeks
        training_weeks = training_years * 52
        validation_weeks = validation_years * 52
        
        # Determine step size based on overlapping preference
        if overlapping:
            # Overlapping: step by half the training period
            step_weeks = training_weeks // 2
            print(f"  - Paso: {step_weeks // 52:.1f} años (50% overlap)")
        else:
            # Non-overlapping: step by full period
            step_weeks = training_weeks + validation_weeks
            print(f"  - Paso: {step_weeks // 52:.1f} años (no overlap)")
        
        folds = []
        inicio_fold = 0
        
        while inicio_fold + training_weeks + validation_weeks <= len(self.serie_weekly):
            train_start = inicio_fold
            train_end = inicio_fold + training_weeks
            val_start = train_end
            val_end = val_start + validation_weeks
            
            train_data = self.serie_weekly.iloc[train_start:train_end].interpolate(method='linear')
            val_data = self.serie_weekly.iloc[val_start:val_end].interpolate(method='linear')
            
            fold = {
                'fold_number': len(folds) + 1,
                'train_start': train_start,
                'train_end': train_end,
                'val_start': val_start,
                'val_end': val_end,
                'train_data': train_data,
                'val_data': val_data,
                'train_weeks': len(train_data),
                'val_weeks': len(val_data)
            }
            
            folds.append(fold)
            inicio_fold += step_weeks
        
        print(f"  - Folds generados: {len(folds)}")
        return folds
    
    def calcular_metricas(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate standard time series metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary with MAE, RMSE, MAPE, R²
        """
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Safe MAPE calculation
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else np.nan
        
        r2 = r2_score(y_true, y_pred)
        
        return {
            'mae': mae,
            'rmse': rmse, 
            'mape': mape,
            'r2': r2
        }
    
    def crear_resultado_fold(self, fold: Dict, metricas: Dict, 
                           extra_info: Optional[Dict] = None) -> Dict:
        """
        Create standardized fold result dictionary
        
        Args:
            fold: Fold configuration dictionary
            metricas: Metrics dictionary from calcular_metricas()
            extra_info: Model-specific additional information
            
        Returns:
            Standardized result dictionary
        """
        resultado = {
            'fold_number': fold['fold_number'],
            'train_start': str(fold['train_data'].index[0].date()),
            'train_end': str(fold['train_data'].index[-1].date()),
            'val_start': str(fold['val_data'].index[0].date()),
            'val_end': str(fold['val_data'].index[-1].date()),
            'train_weeks': fold['train_weeks'],
            'val_weeks': fold['val_weeks'],
            **metricas  # Unpack MAE, RMSE, MAPE, R²
        }
        
        # Add model-specific info
        if extra_info:
            resultado.update(extra_info)
            
        return resultado
    
    def imprimir_resultado_fold(self, resultado: Dict):
        """Print standardized fold result"""
        print(f"\n--- Fold {resultado['fold_number']} ---")
        print(f"Entrenamiento: {resultado['train_start']} a {resultado['train_end']} ({resultado['train_weeks']} semanas)")
        print(f"Validación: {resultado['val_start']} a {resultado['val_end']} ({resultado['val_weeks']} semanas)")
        print(f"MAE: {resultado['mae']:.2f}°C | RMSE: {resultado['rmse']:.2f}°C | MAPE: {resultado['mape']:.2f}% | R²: {resultado['r2']:.4f}")
    
    def calcular_estadisticas_consolidadas(self, resultados: List[Dict]) -> Dict[str, Dict]:
        """Calculate consolidated statistics across all folds"""
        if not resultados:
            return {}
        
        # Extract metrics
        maes = [r['mae'] for r in resultados]
        rmses = [r['rmse'] for r in resultados]
        mapes = [r['mape'] for r in resultados if not np.isnan(r['mape'])]
        r2s = [r['r2'] for r in resultados]
        
        stats = {
            'mae': {'mean': np.mean(maes), 'std': np.std(maes)},
            'rmse': {'mean': np.mean(rmses), 'std': np.std(rmses)},
            'mape': {'mean': np.mean(mapes), 'std': np.std(mapes)} if mapes else {'mean': np.nan, 'std': np.nan},
            'r2': {'mean': np.mean(r2s), 'std': np.std(r2s)},
            'n_folds': len(resultados)
        }
        
        return stats
    
    def imprimir_estadisticas_consolidadas(self, stats: Dict):
        """Print consolidated statistics"""
        print(f"\n{'='*60}")
        print(f"ESTADÍSTICAS CONSOLIDADAS")
        print(f"{'='*60}")
        print(f"Folds evaluados: {stats['n_folds']}")
        print(f"\nMétricas promedio:")
        print(f"  - MAE: {stats['mae']['mean']:.2f}°C ± {stats['mae']['std']:.2f}°C")
        print(f"  - RMSE: {stats['rmse']['mean']:.2f}°C ± {stats['rmse']['std']:.2f}°C")
        print(f"  - MAPE: {stats['mape']['mean']:.2f}% ± {stats['mape']['std']:.2f}%")
        print(f"  - R²: {stats['r2']['mean']:.4f} ± {stats['r2']['std']:.4f}")
    
    @abstractmethod
    def entrenar_modelo(self, fold: Dict) -> any:
        """Train model on fold data - must be implemented by subclass"""
        pass
    
    @abstractmethod
    def predecir_modelo(self, modelo: any, fold: Dict) -> np.ndarray:
        """Generate predictions - must be implemented by subclass"""
        pass
    
    def evaluar_fold(self, fold: Dict) -> Optional[Dict]:
        """
        Evaluate single fold - template method using abstract methods
        
        Args:
            fold: Fold dictionary from generar_folds_temporales()
            
        Returns:
            Result dictionary or None if error
        """
        try:
            print(f"\n--- Fold {fold['fold_number']} ---")
            print(f"Entrenamiento: {fold['train_data'].index[0].date()} a {fold['train_data'].index[-1].date()} ({len(fold['train_data'])} semanas)")
            print(f"Validación: {fold['val_data'].index[0].date()} a {fold['val_data'].index[-1].date()} ({len(fold['val_data'])} semanas)")
            
            modelo = self.entrenar_modelo(fold)
            y_pred = self.predecir_modelo(modelo, fold)
            y_true = fold['val_data'].values
            
            metricas = self.calcular_metricas(y_true, y_pred)
            resultado = self.crear_resultado_fold(fold, metricas)
            
            print(f"MAE: {resultado['mae']:.2f}°C | RMSE: {resultado['rmse']:.2f}°C | MAPE: {resultado['mape']:.2f}% | R²: {resultado['r2']:.4f}")
            
            return resultado
            
        except Exception as e:
            print(f"Error en fold {fold['fold_number']}: {e}")
            return None
    
    def evaluar_folds(self, **fold_config) -> List[Dict]:
        """
        Evaluate all folds with given configuration
        
        Args:
            **fold_config: Arguments passed to generar_folds_temporales()
            
        Returns:
            List of fold results
        """
        print(f"\n{'='*70}")
        print(f"INICIANDO EVALUACIÓN CON FOLDS TEMPORALES")
        print(f"{'='*70}")
        
        folds = self.generar_folds_temporales(**fold_config)
        
        if not folds:
            print("No se pudieron generar folds")
            return []
        
        resultados = []
        for fold in folds:
            resultado = self.evaluar_fold(fold)
            if resultado:
                resultados.append(resultado)
        
        if resultados:
            stats = self.calcular_estadisticas_consolidadas(resultados)
            self.imprimir_estadisticas_consolidadas(stats)
        
        self.resultados_folds = resultados
        return resultados
    
    def guardar_resultados(self, filename: str, extra_header: str = "", model_info: Optional[Dict] = None):
        """Save results to file with standardized format"""
        if not self.resultados_folds:
            print("No hay resultados para guardar")
            return
            
        try:
            # Create directory if needed
            file_path = Path(filename)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("EVALUACIÓN CON FOLDS TEMPORALES\n")
                f.write("="*50 + "\n\n")
                
                # Model-specific information
                if model_info:
                    f.write("CONFIGURACIÓN DEL MODELO:\n")
                    for key, value in model_info.items():
                        f.write(f"  - {key.replace('_', ' ').title()}: {value}\n")
                    f.write("\n")
                
                if extra_header:
                    f.write(f"{extra_header}\n\n")
                
                # Results by fold
                f.write("RESULTADOS POR FOLD:\n")
                f.write("-" * 20 + "\n")
                for resultado in self.resultados_folds:
                    f.write(f"Fold {resultado['fold_number']}:\n")
                    f.write(f"  - Entrenamiento: {resultado['train_start']} a {resultado['train_end']}\n")
                    f.write(f"  - Validación: {resultado['val_start']} a {resultado['val_end']}\n")
                    f.write(f"  - MAE: {resultado['mae']:.2f}°C\n")
                    f.write(f"  - RMSE: {resultado['rmse']:.2f}°C\n")
                    f.write(f"  - MAPE: {resultado['mape']:.2f}%\n")
                    f.write(f"  - R²: {resultado['r2']:.4f}\n\n")
                
                # Consolidated statistics
                stats = self.calcular_estadisticas_consolidadas(self.resultados_folds)
                f.write("ESTADÍSTICAS CONSOLIDADAS:\n")
                f.write("-" * 25 + "\n")
                f.write(f"Folds evaluados: {stats['n_folds']}\n\n")
                f.write(f"MAE promedio: {stats['mae']['mean']:.2f}°C ± {stats['mae']['std']:.2f}°C\n")
                f.write(f"RMSE promedio: {stats['rmse']['mean']:.2f}°C ± {stats['rmse']['std']:.2f}°C\n")
                f.write(f"MAPE promedio: {stats['mape']['mean']:.2f}% ± {stats['mape']['std']:.2f}%\n")
                f.write(f"R² promedio: {stats['r2']['mean']:.4f} ± {stats['r2']['std']:.4f}\n")
                
            print(f"Resultados guardados en: {filename}")
            
        except Exception as e:
            print(f"Error guardando resultados: {e}")
