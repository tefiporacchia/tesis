#!/usr/bin/env python3
"""
Configuraciones LSTM Válidas para Predicción de Temperatura
Configuración principal: balanced_30y_holdout (30 años → 15 años)
"""

# =============================================================================
# CONFIGURACIONES PRINCIPALES
# =============================================================================

def configuraciones_principales():
    """
    Configuraciones principales para predicción de temperatura
    """
    return {
        # === CONFIGURACIÓN PRINCIPAL ===
        'balanced_30y_holdout': {
            'name': 'balanced_30y_holdout',
            'architecture': 'balanced',
            'lookback_weeks': 1560,    # 30 años entrada
            'epochs': 500,
            'batch_size': 4,
            'learning_rate': 0.0001,
            'training_years': 70,      # 70 años entrenamiento, reserva últimos 45
            'description': 'PRINCIPAL: 70 años entrenamiento, 30→15 años evaluación'
        },
        
        # === CONFIGURACIONES DE PRUEBA ===
        'balanced_15y_light': {
            'name': 'balanced_15y_light',
            'architecture': 'balanced',
            'lookback_weeks': 780,     # 15 años entrada
            'epochs': 100,             # Menos épocas para ser más rápido
            'batch_size': 16,          # Batch más grande (menos iteraciones)
            'learning_rate': 0.001,    # Más agresivo para convergencia rápida
            'training_years': 85,      # 85 años entrenamiento, reserva últimos 30
            'description': 'LIGHT: 85 años entrenamiento, 15→15 años (3 horas)'
        },
        
        'balanced_5y_test': {
            'name': 'balanced_5y_test',
            'architecture': 'balanced',
            'lookback_weeks': 260,     # 5 años entrada
            'epochs': 100,
            'batch_size': 16,
            'learning_rate': 0.001,
            'training_years': 30,
            'description': 'PRUEBA: 5 años → 15 años (más rápido)'
        },
        
    # === EXPERIMENTOS SISTEMÁTICOS SIMPLE ===
    'simple_15y_ultra_fast': {
        'name': 'simple_15y_ultra_fast',
        'architecture': 'simple',
        'lookback_weeks': 780,     # 15 años entrada
        'epochs': 50,              
        'batch_size': 32,          
        'learning_rate': 0.001,    
        'training_years': 85,      
        'description': '✅ HECHO: Simple 15→15 años (R²=83.87%)'
    },

    'simple_20y_fast': {
        'name': 'simple_20y_fast',
        'architecture': 'simple',
        'lookback_weeks': 1040,    # 20 años entrada
        'epochs': 50,              
        'batch_size': 32,          
        'learning_rate': 0.001,    
        'training_years': 80,      # 80 años entrenamiento, reserva últimos 35
        'description': 'EXP: Simple 20→15 años (~8 min)'
    },

    'simple_30y_fast': {
        'name': 'simple_30y_fast',
        'architecture': 'simple',
        'lookback_weeks': 1560,    # 30 años entrada
        'epochs': 50,              
        'batch_size': 32,          
        'learning_rate': 0.001,    
        'training_years': 70,      # 70 años entrenamiento, reserva últimos 45
        'description': 'EXP: Simple 30→15 años (~12 min)'
    },

    'simple_15y_more_epochs': {
        'name': 'simple_15y_more_epochs',
        'architecture': 'simple',
        'lookback_weeks': 780,     # 15 años entrada
        'epochs': 100,             # Más épocas
        'batch_size': 32,          
        'learning_rate': 0.001,    
        'training_years': 85,      
        'description': 'EXP: Simple 15→15 años + épocas (~12 min)'
    },

    'simple_15y_aggressive_lr': {
        'name': 'simple_15y_aggressive_lr',
        'architecture': 'simple',
        'lookback_weeks': 780,     # 15 años entrada
        'epochs': 50,              
        'batch_size': 32,          
        'learning_rate': 0.01,     # Learning rate más agresivo
        'training_years': 85,      
        'description': 'EXP: Simple 15→15 años + LR agresivo (~6 min)'
    },

    'simple_15y_big_batch': {
        'name': 'simple_15y_big_batch',
        'architecture': 'simple',
        'lookback_weeks': 780,     # 15 años entrada
        'epochs': 50,              
        'batch_size': 64,          # Batch más grande
        'learning_rate': 0.001,    
        'training_years': 85,      
        'description': 'EXP: Simple 15→15 años + batch grande (~5 min)'
    },

    'simple_1y_quick': {
        'name': 'simple_1y_quick',
        'architecture': 'simple',
        'lookback_weeks': 52,      # 1 año entrada
        'epochs': 50,
        'batch_size': 32,
        'learning_rate': 0.001,
        'training_years': 30,
        'description': 'RÁPIDA: 1 año → 15 años (para pruebas)'
    },

    'simple_40y_sensato': {
        'name': 'simple_40y_sensato',
        'architecture': 'simple',
        'lookback_weeks': 2080,    # 40 años entrada
        'epochs': 100,
        'batch_size': 16,          # Batch más pequeño por el lookback grande
        'learning_rate': 0.0005,   # LR más conservador
        'training_years': 70,      # 70 años entrenamiento
        'description': 'SENSATO: 40 años → 15 años (ratio 2.7:1)'
    },

    # === CONFIGURACIONES DE DESARROLLO CORREGIDAS ===
    'simple_30y_dev_fixed': {
        'name': 'simple_30y_dev_fixed',
        'architecture': 'simple',
        'lookback_weeks': 1560,    # 30 años entrada
        'epochs': 50,              # Rápido para desarrollo
        'batch_size': 16,          
        'learning_rate': 0.001,    
        'training_years': 70,      # 70 años entrenamiento (como antes)
        'description': 'DEV FIXED: 30 años → 15 años, 70 años training, 1 fold'
    },

    'balanced_30y_dev_fixed': {
        'name': 'balanced_30y_dev_fixed',
        'architecture': 'balanced',
        'lookback_weeks': 1560,    # 30 años entrada
        'epochs': 50,              # Rápido para desarrollo
        'batch_size': 8,           # Batch más pequeño para balanced
        'learning_rate': 0.001,    
        'training_years': 70,      # 70 años entrenamiento (como antes)
        'description': 'DEV FIXED: Balanced 30 años → 15 años, 70 años training, 1 fold'
    },

    # === CONFIGURACIONES SECUENCIALES (SIN MEZCLADO) ===
    'simple_30y_sequential': {
        'name': 'simple_30y_sequential',
        'architecture': 'simple',
        'lookback_weeks': 1560,    # 30 años entrada
        'epochs': 50,              
        'batch_size': 16,          
        'learning_rate': 0.001,    
        'training_years': 70,      
        'sequential_training': True,  # ← CLAVE: Entrenamiento cronológico
        'description': 'SECUENCIAL: 30 años → 15 años, entrenamiento cronológico'
    },

    'simple_40y_sequential': {
        'name': 'simple_40y_sequential',
        'architecture': 'simple',
        'lookback_weeks': 2080,    # 40 años entrada
        'epochs': 100,              
        'batch_size': 16,          
        'learning_rate': 0.0005,    
        'training_years': 70,      
        'sequential_training': True,  # ← CLAVE: Entrenamiento cronológico
        'description': 'SECUENCIAL: 40 años → 15 años, entrenamiento cronológico'
    },

    # === EXPERIMENTOS SECUENCIALES ===
    'simple_40y_seq_200ep': {
        'name': 'simple_40y_seq_200ep',
        'architecture': 'simple',
        'lookback_weeks': 2080,    # 40 años entrada
        'epochs': 200,             # ← EXP 1: Más épocas
        'batch_size': 16,          
        'learning_rate': 0.0005,   # Mantener conservador
        'training_years': 70,      
        'sequential_training': True,
        'description': 'EXP 1: SECUENCIAL 40 años, 200 épocas'
    },

    'simple_40y_seq_adaptive': {
        'name': 'simple_40y_seq_adaptive',
        'architecture': 'simple',
        'lookback_weeks': 2080,    # 40 años entrada
        'epochs': 100,              
        'batch_size': 16,          
        'learning_rate': 0.001,    # ← EXP 2: LR más agresivo
        'training_years': 70,      
        'sequential_training': True,
        'description': 'EXP 2: SECUENCIAL 40 años, LR agresivo'
    },

    'simple_40y_seq_batch8': {
        'name': 'simple_40y_seq_batch8',
        'architecture': 'simple',
        'lookback_weeks': 2080,    # 40 años entrada
        'epochs': 100,              
        'batch_size': 8,           # ← EXP 3: Batch más pequeño
        'learning_rate': 0.0005,    
        'training_years': 70,      
        'sequential_training': True,
        'description': 'EXP 3: SECUENCIAL 40 años, batch size 8'
    },

    'balanced_30y_sequential': {
        'name': 'balanced_30y_sequential',
        'architecture': 'balanced', # ← EXP 4: Arquitectura más compleja
        'lookback_weeks': 1560,    # 30 años entrada (más conservador)
        'epochs': 100,              
        'batch_size': 8,           # Batch pequeño por memoria
        'learning_rate': 0.0005,    
        'training_years': 70,      
        'sequential_training': True,
        'description': 'EXP 4: SECUENCIAL 30 años, arquitectura balanced'
    },
    }

# =============================================================================
# FUNCIONES DE ACCESO
# =============================================================================

def obtener_todas_configuraciones():
    """Obtener todas las configuraciones disponibles"""
    return configuraciones_principales()

def obtener_configuracion(nombre):
    """Obtener configuración específica por nombre"""
    return obtener_todas_configuraciones().get(nombre)

