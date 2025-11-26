from abc import ABC, abstractmethod
import pandas as pd
from datetime import datetime

class BaseModeloTemperatura(ABC):
    
    def __init__(self, data_path='data/CABA_INTERPOLATED.csv'):
        self.data_path = data_path
        self.df = None
        self.fecha_inicio = None
        self.entrenado = False
        
    def load_data(self):
        self.df = pd.read_csv(self.data_path)
        
        self.df['fecha_dt'] = pd.to_datetime(self.df['Date'])
        self.fecha_inicio = self.df['fecha_dt'].min()
        self.df['dias_desde_inicio'] = (self.df['fecha_dt'] - self.fecha_inicio).dt.days
        
        print(f"Data loaded: {len(self.df)} records")
        print(f"Period: {self.fecha_inicio.date()} to {self.df['fecha_dt'].max().date()}")
        
    @abstractmethod
    def train(self):
        pass
        
    @abstractmethod
    def predict_temperature(self, dia, mes, año):
        pass
        
    def validate_prediction_date(self, dia, mes, año):
        try:
            fecha_objetivo = datetime(año, mes, dia)
            
            # If we don't have data loaded, load it to get the last date
            if self.df is None:
                self.load_data()
            
            # Get the last date from the dataset
            fecha_ultima_datos = self.df['fecha_dt'].max()
            
            # Allow dates up to 15 years in the future from the last dataset date
            fecha_maxima = fecha_ultima_datos.replace(year=fecha_ultima_datos.year + 15)
            
            if fecha_objetivo > fecha_maxima:
                print(f"Error: Date cannot be more than 15 years in the future from the last dataset date")
                print(f"Last dataset date: {fecha_ultima_datos.date()}")
                print(f"Maximum allowed date: {fecha_maxima.date()}")
                return False
                
            # Allow dates from the last dataset date onwards (for testing)
            if fecha_objetivo < fecha_ultima_datos:
                print(f"Error: Date cannot be earlier than the last dataset date ({fecha_ultima_datos.date()})")
                return False
                
            return True
        except ValueError:
            print("Error: Invalid date")
            return False
            
    def convert_to_weekly_data(self, drop_na=True):
        """
        Convert daily temperature data to weekly averages.
        
        Args:
            drop_na (bool): Whether to drop NaN values after resampling
            
        Returns:
            pandas.Series: Weekly temperature averages
        """
        if self.df is None:
            self.load_data()
        
        # Sort data and create time series
        df_sorted = self.df.sort_values('fecha_dt')
        serie_temporal = df_sorted.set_index('fecha_dt')['Temperature']
        
        # Convert to weekly averages
        serie_weekly = serie_temporal.resample('W').mean()
        
        if drop_na:
            serie_weekly = serie_weekly.dropna()
        
        return serie_weekly
        
    def get_statistics(self):
        return {
            'start_date': self.fecha_inicio,
            'total_records': len(self.df) if self.df is not None else 0,
            'trained': self.entrenado
        } 