"""
model_utils.py
Backend matematico para la prediccion de acciones con LSTM.
Contiene las funciones de descarga de datos, preparacion de secuencias,
entrenamiento del modelo y generacion de conclusiones de mercado.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import Callback


def descargar_datos(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Descarga el historico de precios de un ticker usando yfinance.

    Parametros:
        ticker (str): simbolo bursatil, ej. 'AAPL'
        start_date (str): fecha inicial 'YYYY-MM-DD'
        end_date (str): fecha final 'YYYY-MM-DD'

    Retorna:
        pd.DataFrame con columnas OHLCV indexado por fecha.

    Lanza:
        ValueError si el ticker no existe o no hay datos suficientes.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        raise ValueError("Debes ingresar un ticker (ej. AAPL, TSLA, META).")

    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
    except Exception as e:
        raise ValueError(f"Error al descargar datos de '{ticker}': {e}")

    if df is None or df.empty:
        raise ValueError(
            f"No se encontraron datos para el ticker '{ticker}'. "
            "Verifica que el simbolo sea correcto."
        )

    # yfinance puede devolver columnas MultiIndex (a veces con el ticker en el
    # nivel 0, a veces en el nivel 1, segun la version instalada). Se detecta
    # cual nivel contiene los nombres estandar (Open/High/Low/Close/Volume) y
    # se usa ese, para no terminar con columnas repetidas o mal nombradas.
    if isinstance(df.columns, pd.MultiIndex):
        columnas_ohlcv = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        nivel = 0 if set(df.columns.get_level_values(0)) & columnas_ohlcv else -1
        df.columns = df.columns.get_level_values(nivel)

    # Por seguridad, se eliminan columnas duplicadas (se conserva la primera).
    # Sin esto, `df['Close']` podria devolver mas de una columna y romper
    # cualquier calculo que espere un solo numero (escalar).
    df = df.loc[:, ~df.columns.duplicated()]

    df = df.dropna()

    if len(df) < 100:
        raise ValueError(
            f"Datos insuficientes para '{ticker}' ({len(df)} registros). "
            "Prueba con un rango de fechas mas amplio."
        )

    return df


def preparar_datos(df: pd.DataFrame, time_step: int = 60):
    """
    Prepara los datos para la red LSTM a partir de la columna 'Close'.

    - Escala los precios entre 0 y 1 con MinMaxScaler (ajustado solo con
      datos de entrenamiento, para evitar fuga de informacion)
    - Divide en 80% entrenamiento / 20% validacion
    - Genera secuencias tridimensionales (muestras, time_step, 1)

    Retorna:
        X_train, Y_train, X_test, Y_test, scaler, datos_validacion_reales
    """
    if 'Close' not in df.columns:
        raise ValueError("El DataFrame no contiene la columna 'Close'.")

    precios = df[['Close']].values

    if len(precios) <= time_step + 10:
        raise ValueError(
            f"Se necesitan mas registros para una ventana de {time_step} dias "
            f"(hay {len(precios)}). Reduce la ventana o amplia el rango de fechas."
        )

    split_idx = int(len(precios) * 0.8)
    datos_entrenamiento = precios[:split_idx]
    datos_validacion = precios[split_idx:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    entrenamiento_escalado = scaler.fit_transform(datos_entrenamiento)

    # Se incluyen los ultimos "time_step" puntos de entrenamiento para poder
    # predecir desde el primer dato del set de validacion
    entrada_validacion = precios[split_idx - time_step:]
    validacion_escalada = scaler.transform(entrada_validacion)

    def crear_secuencias(datos_escalados, time_step):
        X, Y = [], []
        for i in range(time_step, len(datos_escalados)):
            X.append(datos_escalados[i - time_step:i, 0])
            Y.append(datos_escalados[i, 0])
        return np.array(X), np.array(Y)

    X_train, Y_train = crear_secuencias(entrenamiento_escalado, time_step)
    X_test, Y_test = crear_secuencias(validacion_escalada, time_step)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(
            "No hay suficientes datos para generar secuencias de entrenamiento "
            "y validacion. Intenta con un rango de fechas mas amplio."
        )

    X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    return X_train, Y_train, X_test, Y_test, scaler, datos_validacion


def crear_y_entrenar_modelo(X_train, Y_train, epochs: int = 20, batch_size: int = 32,
                             progress_callback=None):
    """
    Crea y entrena una red LSTM:
    - 1 capa LSTM (50 unidades)
    - 1 capa Dense (1 unidad de salida)
    - Optimizador 'rmsprop', perdida 'mse'

    Parametros:
        progress_callback: funcion opcional callback(epoch, total_epochs, loss),
                            usada para actualizar la barra de progreso en Streamlit.

    Retorna:
        Modelo de Keras entrenado.
    """
    if X_train.shape[0] == 0:
        raise ValueError("X_train esta vacio, no se puede entrenar el modelo.")

    dim_entrada = (X_train.shape[1], 1)
    dim_salida = 1
    unidades_lstm = 50

    modelo = Sequential()
    modelo.add(LSTM(units=unidades_lstm, input_shape=dim_entrada))
    modelo.add(Dense(units=dim_salida))
    modelo.compile(optimizer='rmsprop', loss='mse')

    callbacks = []
    if progress_callback is not None:
        class ProgresoCallback(Callback):
            def on_epoch_end(self, epoch, logs=None):
                logs = logs or {}
                progress_callback(epoch + 1, epochs, logs.get('loss', 0.0))
        callbacks.append(ProgresoCallback())

    modelo.fit(
        X_train, Y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=callbacks,
    )

    return modelo


def calcular_certeza(valores_reales, prediccion) -> dict:
    """
    Estima que tan confiable es el escenario predicho, basandose en el
    desempeno HISTORICO del modelo sobre el set de validacion (datos reales
    que el modelo nunca vio durante el entrenamiento). No es una garantia
    del futuro, es una medida de que tan bien se comporto el modelo en el
    pasado reciente.

    Combina dos medidas:
      - certeza_precio: que tan cerca estuvo la prediccion del valor real
        en promedio. Se calcula como 100% - MAPE (error porcentual
        absoluto medio). Ejemplo: si en promedio el modelo se equivoco
        un 3% en el precio, la certeza de precio es 97%.
      - precision_direccional: en que porcentaje de los dias el modelo
        acerto si el precio iba a subir o bajar respecto al dia anterior
        (aunque el monto exacto no coincida). Ejemplo: si de 100 dias
        acerto la direccion en 68, la precision direccional es 68%.

    Retorna:
        dict con: certeza_precio, precision_direccional, certeza_global, mape
    """
    valores_reales = np.asarray(valores_reales, dtype=float).flatten()
    prediccion = np.asarray(prediccion, dtype=float).flatten()

    if len(valores_reales) == 0 or len(prediccion) == 0:
        raise ValueError("No hay suficientes datos de validacion para calcular la certeza.")

    # Evitar division por cero si algun valor real fuese 0
    mask = valores_reales != 0
    errores_pct = np.abs((valores_reales[mask] - prediccion[mask]) / valores_reales[mask]) * 100
    mape = float(np.mean(errores_pct)) if len(errores_pct) > 0 else 100.0
    certeza_precio = max(0.0, 100.0 - mape)

    if len(valores_reales) > 1:
        direccion_real = np.diff(valores_reales) > 0
        direccion_pred = np.diff(prediccion) > 0
        precision_direccional = float(np.mean(direccion_real == direccion_pred) * 100)
    else:
        precision_direccional = certeza_precio

    certeza_global = (certeza_precio + precision_direccional) / 2

    return {
        "certeza_precio": round(certeza_precio, 1),
        "precision_direccional": round(precision_direccional, 1),
        "certeza_global": round(certeza_global, 1),
        "mape": round(mape, 2),
    }


def asegurar_escalar(valor) -> float:
    """
    Convierte de forma segura un valor (float, numpy scalar, array de 1
    elemento o Series de 1 elemento) a un float nativo de Python.

    Se usa como unica puerta de entrada antes de cualquier comparacion
    (`==`, `<`, `>`) para evitar el error "The truth value of an array
    with more than one element is ambiguous", que ocurre cuando por error
    se compara un array/Series de mas de un elemento en un `if`.
    """
    arreglo = np.asarray(valor).reshape(-1)
    if arreglo.size == 0:
        raise ValueError("No hay un valor numerico disponible para procesar.")
    return float(arreglo[0])


def generar_conclusion(precio_actual: float, precio_predicho: float) -> str:
    """
    Compara el precio actual con el precio predicho para el dia siguiente.

    Retorna:
        'ALCISTA' si sube mas de 0.5%
        'BAJISTA' si baja mas de 0.5%
        'LATERAL' en caso contrario
    """
    precio_actual = asegurar_escalar(precio_actual)
    precio_predicho = asegurar_escalar(precio_predicho)

    if precio_actual == 0:
        raise ValueError("El precio actual no puede ser cero.")

    variacion_pct = ((precio_predicho - precio_actual) / precio_actual) * 100

    if variacion_pct > 0.5:
        return 'ALCISTA'
    elif variacion_pct < -0.5:
        return 'BAJISTA'
    else:
        return 'LATERAL'