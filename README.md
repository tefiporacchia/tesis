# Temperature Predictions

Proyecto de predicción de temperaturas usando múltiples modelos de machine learning y series temporales.

## Estructura del Proyecto

```
TemperaturePredictions/
├── data/                    # Datos de temperatura
│   └── CABA_INTERPOLATED.csv
│
├── src/                     # Código fuente principal
│   ├── models/              # Modelos de predicción (LSTM, Prophet, SARIMA, etc.)
│   ├── evaluators/          # Evaluadores con cross-validation temporal
│   │   └── configs/         # Configuraciones de modelos
│   ├── utils/               # Utilidades (carga de datos, etc.)
│   └── scripts/             # Scripts de análisis
│
├── scripts/                 # Scripts ejecutables principales
│   └── train_lstm.py        # Entrenar modelo LSTM
│
├── results/                 # Resultados de experimentos
│   ├── lstm/
│   ├── prophet/
│   ├── sarima/
│   └── promedio_movil/
│
└── saved_models/            # Modelos entrenados guardados
```

## Modelos Implementados

- **LSTM**: Red neuronal recurrente para predicción de series temporales
- **Prophet**: Modelo de forecasting de Facebook
- **SARIMA**: Modelo estadístico ARIMA estacional
- **Promedio Móvil**: Baseline simple
- **Regresión Lineal**: Modelo básico

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

### Entrenar modelo LSTM

```bash
python scripts/train_lstm.py balanced_52w_100ep_32bs
```

### Evaluar con cross-validation temporal

Los evaluadores en `src/evaluators/` implementan cross-validation temporal con folds no solapados usando la clase base `BaseFoldEvaluator`.

## Requisitos

Ver `requirements.txt` para la lista completa de dependencias.

## Notas

- Los datos se encuentran en `data/CABA_INTERPOLATED.csv`
- Los resultados se guardan en `results/` organizados por modelo
- Los modelos entrenados se pueden guardar en `saved_models/`
- Las rutas se manejan automáticamente usando `pathlib` para mayor robustez

