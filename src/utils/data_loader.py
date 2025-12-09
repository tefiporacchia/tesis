import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

from .paths import get_data_path

def load_temperature_data(archivo_csv=None):
    """
    Load temperature data from CSV file and prepare it for analysis
    
    Args:
        archivo_csv (str, optional): Path to the CSV file. If None, uses default path.
        
    Returns:
        pd.DataFrame: Processed DataFrame with temperature data
    """
    if archivo_csv is None:
        archivo_csv = get_data_path()
    
    df = pd.read_csv(archivo_csv)
    
    # Convert date column to datetime
    df['fecha_dt'] = pd.to_datetime(df['Date'])
    
    # Calculate days since start
    fecha_inicio = df['fecha_dt'].min()
    df['dias_desde_inicio'] = (df['fecha_dt'] - fecha_inicio).dt.days
    
    print(f"Data loaded successfully: {len(df)} records")
    print(f"Period: {fecha_inicio.date()} to {df['fecha_dt'].max().date()}")
    
    return df

def validate_data(df):
    """
    Validate the loaded data
    
    Args:
        df (pd.DataFrame): DataFrame to validate
        
    Returns:
        bool: True if data is valid, False otherwise
    """
    if df is None or df.empty:
        print("Error: Empty DataFrame")
        return False
        
    required_columns = ['Date', 'Temperature', 'Place']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        print(f"Error: Missing columns: {missing_columns}")
        return False
        
    # Check for missing values in temperature
    missing_temp = df['Temperature'].isnull().sum()
    if missing_temp > 0:
        print(f"Warning: {missing_temp} missing temperature values found")
        
    print("Data validation passed")
    return True 