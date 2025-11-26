#!/usr/bin/env python3

from statsmodels.tsa.statespace.sarimax import SARIMAX


class SARIMACore:
    
    @staticmethod
    def create_model(data, order=(1, 1, 1), seasonal_order=(2, 1, 2, 52)):
        return SARIMAX(
            data,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
    
    @staticmethod
    def fit_model(model, maxiter=200, disp=False):
        return model.fit(disp=disp, maxiter=maxiter)



