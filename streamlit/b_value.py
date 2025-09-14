import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from seismostats.analysis.estimate_mc import estimate_mc_maxc,estimate_mc_ks
from seismostats.analysis import estimate_b, b_significant_1D,estimate_b_kijko_smit
from eqcorrscan.utils.mag_calc import calc_b_value, dist_calc
from seismostats.analysis import UtsuBValueEstimator

def calculate_b_value(df):
    """
    Calcula el b-value usando el estimador de Utsu, aplicando una ventana de 50 eventos anteriores.
    """
    # Inicializar la columna con NaN
    df['b_value'] = float('nan')
    bin_size = 0.1  # Tamaño del bin para el cálculo de b-value
    my_estimator = UtsuBValueEstimator()
    # Usar posiciones reales con iloc
    for pos in range(50, len(df)):
        # Extraer los últimos 50 valores de la columna por posición
        magnitudes = df['mag'].iloc[pos - 50 : pos].values

        
        mc_result_ks = estimate_mc_maxc(magnitudes, bin_size)



        mc_ks = float(mc_result_ks[0])
        # Filtrar magnitudes por >= Mc
        filtered = magnitudes[magnitudes >= mc_ks]
        if len(filtered) == 0:
            continue  # evitar errores si no hay datos válidos
          
        # Calcular b-value
     
         
        my_estimator.calculate(magnitudes=magnitudes, mc=mc_ks, delta_m=0.1)

        b_value= my_estimator.b_value
        df.loc[df.index[pos], 'b_value'] = b_value


    return df
