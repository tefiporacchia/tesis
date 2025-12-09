#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, pacf

def load_data():
    from src.utils.paths import get_data_path
    df = pd.read_csv(get_data_path())
    df['fecha_dt'] = pd.to_datetime(df['Date'])
    df = df.sort_values('fecha_dt')
    
    serie_diaria = df.set_index('fecha_dt')['Temperature']
    serie_semanal = serie_diaria.resample('W').mean()
    
    return serie_semanal

def analizar_parametros_no_estacionales(serie_semanal):
    print("=" * 60)
    print("ANÁLISIS PARÁMETROS NO ESTACIONALES (p, d, q)")
    print("=" * 60)
    
    serie_diff = serie_semanal.diff().dropna()
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Identificación de parámetros p, q (serie con d=1)', fontsize=14, fontweight='bold')
    
    plot_acf(serie_diff, lags=20, ax=axes[0], alpha=0.05)
    axes[0].set_title('ACF → Para identificar q\n(¿Dónde se corta?)', fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    plot_pacf(serie_diff, lags=20, ax=axes[1], alpha=0.05)
    axes[1].set_title('PACF → Para identificar p\n(¿Dónde se corta?)', fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    acf_values = acf(serie_diff, nlags=10, fft=True)
    pacf_values = pacf(serie_diff, nlags=10)
    
    print(f"\nValores ACF (primeros 10 lags):")
    for i in range(1, 11):
        significativo = "Significativo" if abs(acf_values[i]) > 0.025 else "No significativo"
        print(f"  Lag {i}: {acf_values[i]:6.3f} {significativo}")
    
    print(f"\nValores PACF (primeros 10 lags):")
    for i in range(1, 11):
        significativo = "Significativo" if abs(pacf_values[i]) > 0.025 else "No significativo"
        print(f"  Lag {i}: {pacf_values[i]:6.3f} {significativo}")
    
    print(f"\nINTERPRETACIÓN (Box-Jenkins):")
    
    def identificar_corte(valores, nombre):
        # Buscar corte significativo según metodología Box-Jenkins
        corte = 1  # Default conservador
        
        print(f"\n  Análisis {nombre}:")
        for i in range(1, min(5, len(valores))):
            ratio_decaimiento = abs(valores[i]) / abs(valores[1]) if abs(valores[1]) > 0 else 0
            print(f"    Lag {i}: {valores[i]:6.3f} (decae {(1-ratio_decaimiento)*100:.1f}% vs lag 1)")
            
            # Criterios de corte Box-Jenkins
            if i == 1:
                continue
            elif abs(valores[i]) < 0.05:  # Threshold estricto
                print(f"    → Corte en lag {i-1}: valor muy pequeño")
                corte = i - 1
                break
            elif ratio_decaimiento < 0.3:  # Decae 70% o más
                print(f"    → Corte en lag {i-1}: decaimiento significativo")
                corte = i - 1
                break
            elif i == 2 and abs(valores[i]) < abs(valores[1]) * 0.5:  # Decae 50% en lag 2
                print(f"    → Corte en lag 1: decaimiento moderado temprano")
                corte = 1
                break
        
        return max(1, corte)
    
    q_identificado = identificar_corte(acf_values, "ACF")
    p_identificado = identificar_corte(pacf_values, "PACF")
    
    print(f"\n  RESULTADO:")
    print(f"  ACF → q = {q_identificado} (parámetro MA)")
    print(f"  PACF → p = {p_identificado} (parámetro AR)")
    print(f"  d = 1 (diferenciación aplicada)")
    
    return p_identificado, 1, q_identificado

def analizar_parametros_estacionales(serie_semanal):
    print("\n" + "=" * 60)
    print("ANÁLISIS PARÁMETROS ESTACIONALES (P, D, Q)")
    print("=" * 60)
    
    serie_seasonal_diff = serie_semanal.diff(52).diff().dropna()
    
    print(f"Serie original: {len(serie_semanal)} observaciones")
    print(f"Serie diff estacional: {len(serie_seasonal_diff)} observaciones")
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Identificación de parámetros P, Q (serie con d=1, D=1)', fontsize=14, fontweight='bold')
    
    plot_acf(serie_seasonal_diff, lags=104, ax=axes[0], alpha=0.05)
    axes[0].set_title('ACF Estacional → Para identificar Q\n(¿Cortes en lag 52, 104?)', fontweight='bold')
    axes[0].axvline(x=52, color='red', linestyle='--', alpha=0.7, label='52 semanas')
    axes[0].axvline(x=104, color='red', linestyle='--', alpha=0.7, label='104 semanas')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    plot_pacf(serie_seasonal_diff, lags=104, ax=axes[1], alpha=0.05)
    axes[1].set_title('PACF Estacional → Para identificar P\n(¿Cortes en lag 52, 104?)', fontweight='bold')
    axes[1].axvline(x=52, color='red', linestyle='--', alpha=0.7, label='52 semanas')
    axes[1].axvline(x=104, color='red', linestyle='--', alpha=0.7, label='104 semanas')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    acf_seasonal = acf(serie_seasonal_diff, nlags=110, fft=True)
    pacf_seasonal = pacf(serie_seasonal_diff, nlags=110)
    
    print(f"\nANÁLISIS EN LAGS ESTACIONALES:")
    
    lags_estacionales = [52, 104]
    
    print(f"\nACF en lags estacionales:")
    for lag in lags_estacionales:
        if lag < len(acf_seasonal):
            significativo = "Significativo" if abs(acf_seasonal[lag]) > 0.025 else "No significativo"
            print(f"  Lag {lag}: {acf_seasonal[lag]:6.3f} {significativo}")
    
    print(f"\nPACF en lags estacionales:")
    for lag in lags_estacionales:
        if lag < len(pacf_seasonal):
            significativo = "Significativo" if abs(pacf_seasonal[lag]) > 0.025 else "No significativo"
            print(f"  Lag {lag}: {pacf_seasonal[lag]:6.3f} {significativo}")
    
    def identificar_parametros_estacionales(acf_est, pacf_est):
        # Análisis más sofisticado para parámetros estacionales
        P = 1  # Default
        Q = 1  # Default
        
        print(f"\n  Análisis ACF estacional (Q):")
        if len(acf_est) > 52:
            acf_52 = abs(acf_est[52])
            print(f"    Lag 52: {acf_est[52]:6.3f} ({'Fuerte' if acf_52 > 0.2 else 'Moderado' if acf_52 > 0.05 else 'Débil'})")
            
            if len(acf_est) > 104:
                acf_104 = abs(acf_est[104])
                ratio_104_52 = acf_104 / acf_52 if acf_52 > 0 else 0
                print(f"    Lag 104: {acf_est[104]:6.3f} (ratio vs 52: {ratio_104_52:.2f})")
                
                if acf_52 > 0.1 and acf_104 > 0.05 and ratio_104_52 > 0.3:
                    Q = 2
                    print(f"    → Q = 2: Ambos lags significativos")
                else:
                    Q = 1
                    print(f"    → Q = 1: Solo lag 52 dominante")
        
        print(f"\n  Análisis PACF estacional (P):")
        if len(pacf_est) > 52:
            pacf_52 = abs(pacf_est[52])
            print(f"    Lag 52: {pacf_est[52]:6.3f} ({'Fuerte' if pacf_52 > 0.2 else 'Moderado' if pacf_52 > 0.05 else 'Débil'})")
            
            if len(pacf_est) > 104:
                pacf_104 = abs(pacf_est[104])
                ratio_104_52 = pacf_104 / pacf_52 if pacf_52 > 0 else 0
                print(f"    Lag 104: {pacf_est[104]:6.3f} (ratio vs 52: {ratio_104_52:.2f})")
                
                if pacf_52 > 0.1 and pacf_104 > 0.05 and ratio_104_52 > 0.3:
                    P = 2
                    print(f"    → P = 2: Ambos lags significativos")
                else:
                    P = 1
                    print(f"    → P = 1: Solo lag 52 dominante")
        
        return P, Q
    
    P_recomendado, Q_recomendado = identificar_parametros_estacionales(acf_seasonal, pacf_seasonal)
    
    print(f"\nINTERPRETACIÓN ESTACIONAL:")
    print(f"  P = {P_recomendado} (parámetro AR estacional)")
    print(f"  D = 1 (diferenciación estacional)")
    print(f"  Q = {Q_recomendado} (parámetro MA estacional)")
    print(f"  s = 52 (período estacional semanal)")
    
    return P_recomendado, 1, Q_recomendado

def main():
    print("IDENTIFICACIÓN MANUAL DE PARÁMETROS SARIMA")
    print("Metodología Box-Jenkins con criterios de corte refinados")
    print()
    
    serie_semanal = load_data()
    
    p, d, q = analizar_parametros_no_estacionales(serie_semanal)
    
    P, D, Q = analizar_parametros_estacionales(serie_semanal)
    
    print("\n" + "="*60)
    print("PARÁMETROS IDENTIFICADOS MANUALMENTE")
    print("="*60)
    print(f"sugerido: SARIMA({p},{d},{q})({P},{D},{Q},52)")
    print()
    print(f"Interpretación:")
    print(f"  p={p}: Usa {p} temperatura(s) pasada(s)")
    print(f"  d={d}: Aplica {d} diferenciación regular")
    print(f"  q={q}: Usa {q} error(es) pasado(s)")
    print(f"  P={P}: Usa {P} período(s) estacional(es) pasado(s)")
    print(f"  D={D}: Aplica {D} diferenciación estacional")
    print(f"  Q={Q}: Usa {Q} error(es) estacional(es) pasado(s)")
    print(f"  s=52: Período estacional de 52 semanas")

if __name__ == "__main__":
    main()