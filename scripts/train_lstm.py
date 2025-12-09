#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejecutar LSTM Refactorizado - Using BaseFoldEvaluator with predefined configurations
Same functionality as ejecutar_lstm_folds.py + lstm_folds_evaluator.py but refactored
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ejecutar LSTM Refactorizado - Using BaseFoldEvaluator with predefined configurations
Same functionality as ejecutar_lstm_folds.py + lstm_folds_evaluator.py but refactored
"""

import sys
from pathlib import Path

# Add project root to path using pyprojroot (professional approach)
try:
    import pyprojroot
    project_root = Path(pyprojroot.here())
    sys.path.insert(0, str(project_root))
except ImportError:
    # Fallback if pyprojroot not available
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

from src.evaluators.lstm_fold_evaluator_refactored import LSTMFoldEvaluatorRefactored
from src.evaluators.configs.lstm_configuraciones import obtener_configuracion
from src.utils.paths import get_data_path, get_results_path


def main():
    print("EJECUTANDO EVALUACIÓN LSTM REFACTORIZADA CON FOLDS TEMPORALES")
    print("="*70)
    
    try:
        # Check command line arguments
        if len(sys.argv) < 2:
            print("Error: Debes especificar una configuración")
            print("\n Ejemplos:")
            print("   python train_lstm.py balanced_52w_100ep_32bs")
            print("   python train_lstm.py simple_104w_200ep_32bs")
            print("   python train_lstm.py balanced_260w_300ep_32bs_50yr")
            return
            
        config_name = sys.argv[1]
        
        # Get configuration
        config = obtener_configuracion(config_name)
        
        if not config:
            print(f"❌ Configuración '{config_name}' no encontrada.")
            print("💡 Ejemplo de uso:")
            print("   python train_lstm.py balanced_52w_100ep_32bs")
            return
        
        print(f"\n🔧 Configuración seleccionada: {config['name']}")
        print("Parámetros del modelo:")
        print(f"  - Arquitectura: {config['architecture']}")
        print(f"  - Lookback: {config['lookback_weeks']} semanas ({config['lookback_weeks']//52:.1f} años)")
        print(f"  - Épocas: {config['epochs']}")
        print(f"  - Batch size: {config['batch_size']}")
        print(f"  - Learning rate: {config['learning_rate']}")
        
        # Determine training years
        training_years = config.get('training_years', 40)
        validation_years = 15
        
        print(f"  - Training: {training_years} años")
        print(f"  - Validation: {validation_years} años")
        print()
        
        # Create refactored evaluator with configuration parameters
        sequential_training = config.get('sequential_training', False)
        evaluador = LSTMFoldEvaluatorRefactored(
            data_path=str(get_data_path()),
            architecture=config['architecture'],
            lookback_weeks=config['lookback_weeks'],
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            learning_rate=config['learning_rate'],
            sequential_training=sequential_training
        )
        
        # Execute evaluation with folds (same as original: non-overlapping)
        print("Iniciando evaluación con folds temporales...")
        resultados_folds = evaluador.evaluar_folds(
            training_years=training_years,
            validation_years=validation_years,
            overlapping=False  # Same as original: non-overlapping
        )
        
        if resultados_folds:
            # Note: Statistics already calculated and printed by evaluador.evaluar_folds()
            
            # Save results using evaluator method - eliminates code duplication
            filename = str(get_results_path('lstm', f'lstm_refactored_{config["name"]}.txt'))
            
            # Model-specific information for LSTM
            model_info = {
                'Nombre': config_name,
                'Arquitectura': evaluador.architecture,
                'Lookback': f"{evaluador.lookback_weeks} semanas ({evaluador.lookback_weeks//52:.1f} años)",
                'Épocas': evaluador.epochs,
                'Batch_size': evaluador.batch_size,
                'Learning_rate': evaluador.learning_rate
            }
            
            evaluador.guardar_resultados(filename, model_info=model_info)
            print(f"\nResultados guardados en: {filename}")
            
            print("\nEvaluación completada exitosamente!")
            
        else:
            print("No se obtuvieron resultados de la evaluación")
            
    except KeyboardInterrupt:
        print("\nEvaluación cancelada")
    except Exception as e:
        print(f"\nError durante la evaluación: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
