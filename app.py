"""
app.py
Interfaz web en Streamlit para la prediccion de precios de acciones con LSTM.
El usuario ingresa un ticker, el modelo se entrena en tiempo real sobre datos
descargados de Yahoo Finance y se muestra la prediccion junto con metricas clave.
"""

import datetime as dt

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from model_utils import (
    descargar_datos,
    preparar_datos,
    crear_y_entrenar_modelo,
    calcular_certeza,
    generar_conclusion,
    asegurar_escalar,
)

# --------------------------------------------------------------------------
# Configuracion de pagina
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediccion de Acciones",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS: se usan las variables de tema nativas de Streamlit (--text-color,
# --secondary-background-color, etc.) en vez de colores fijos, para que el
# texto se lea correctamente tanto en modo claro como en modo oscuro.
st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem; max-width: 1100px; padding-bottom: 3rem;}

        div[data-testid="stMetric"] {
            background-color: var(--secondary-background-color);
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 6px;
            padding: 14px 16px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div {
            color: var(--text-color) !important;
        }

        .marca-agua {
            position: fixed;
            bottom: 6px;
            right: 14px;
            font-size: 11px;
            color: var(--text-color);
            opacity: 0.35;
            z-index: 999;
            pointer-events: none;
        }
    </style>
    <div class="marca-agua">dev by Inti Olaya</div>
    """,
    unsafe_allow_html=True,
)

st.title("Prediccion de Acciones con LSTM")
st.caption("Red neuronal recurrente entrenada sobre datos historicos reales de Yahoo Finance. dev by Inti Olaya. No constituye asesoria financiera.")

# --------------------------------------------------------------------------
# Sidebar: parametros de entrada
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Parametros")

    with st.expander("¿Que significa cada parametro?", expanded=False):
        st.markdown(
            """
**Ticker**
El simbolo con el que una empresa cotiza en bolsa.
*Ejemplo:* `AAPL` = Apple, `TSLA` = Tesla, `META` = Meta.

**Años de historico**
Cuantos años hacia atras se descargan para entrenar al modelo.
*Ejemplo:* con 8 años, el modelo aprende del comportamiento del precio
desde hace 8 años hasta hoy.

**Ventana temporal (dias)**
Cuantos dias pasados mira el modelo antes de estimar el siguiente.
*Ejemplo:* con 60, el modelo usa los ultimos 60 precios para predecir
el precio del dia 61.

**Epocas de entrenamiento**
Cuantas veces el modelo repasa todo el historico para ajustar sus
parametros internos.
*Ejemplo:* con 20 epocas, el modelo "estudia" el historico completo
20 veces; mas epocas pueden mejorar el ajuste, pero tardan mas.
            """
        )

    ticker = st.text_input(
        "Ticker",
        value="AAPL",
        help="Simbolo bursatil. Ejemplos: AAPL (Apple), TSLA (Tesla), META (Meta).",
    ).strip().upper()

    anios_historia = st.slider(
        "Años de historico",
        min_value=2, max_value=15, value=8,
        help="Ejemplo: 8 = se entrena con datos desde hace 8 años hasta hoy.",
    )

    time_step = st.slider(
        "Ventana temporal (dias)",
        min_value=20, max_value=90, value=60,
        help="Ejemplo: 60 = usa los ultimos 60 dias de precio para predecir el dia siguiente.",
    )

    epochs = st.slider(
        "Epocas de entrenamiento",
        min_value=5, max_value=50, value=20,
        help="Ejemplo: 20 = el modelo repasa todo el historico 20 veces antes de predecir.",
    )

    ejecutar = st.button("Ejecutar Modelo", type="primary", use_container_width=True)

# --------------------------------------------------------------------------
# Ejecucion del pipeline
# --------------------------------------------------------------------------
if ejecutar:
    if not ticker:
        st.error("Ingresa un ticker valido.")
        st.stop()

    fecha_fin = dt.date.today()
    fecha_inicio = fecha_fin - dt.timedelta(days=365 * anios_historia)

    try:
        # --- Descarga de datos ---
        with st.spinner(f"Descargando datos de {ticker}..."):
            df = descargar_datos(
                ticker,
                fecha_inicio.strftime("%Y-%m-%d"),
                fecha_fin.strftime("%Y-%m-%d"),
            )

        # --- Preparacion de datos ---
        with st.spinner("Preparando secuencias de entrenamiento..."):
            # Y_test no se usa: la comparacion real se hace contra
            # `datos_validacion` (precios reales sin escalar).
            X_train, Y_train, X_test, _Y_test, scaler, datos_validacion = preparar_datos(
                df, time_step=time_step
            )

        # --- Entrenamiento con barra de progreso ---
        st.subheader("Entrenamiento del modelo")
        barra_progreso = st.progress(0, text="Iniciando entrenamiento...")

        def actualizar_progreso(epoch, total_epochs, loss):
            pct = int((epoch / total_epochs) * 100)
            barra_progreso.progress(
                pct, text=f"Epoca {epoch}/{total_epochs} - perdida (mse): {loss:.5f}"
            )

        modelo = crear_y_entrenar_modelo(
            X_train, Y_train, epochs=epochs, progress_callback=actualizar_progreso
        )
        barra_progreso.progress(100, text="Entrenamiento completado.")

        # --- Prediccion sobre el set de validacion ---
        with st.spinner("Generando predicciones..."):
            prediccion_escalada = modelo.predict(X_test, verbose=0)
            prediccion = scaler.inverse_transform(prediccion_escalada)
            # `datos_validacion` (devuelto por preparar_datos) ya tiene la
            # misma longitud que `prediccion`: NO se debe volver a recortar
            # con [time_step:] aqui, porque preparar_datos ya usó esos
            # `time_step` puntos extra (tomados del final del set de
            # entrenamiento) solo como "contexto" para generar la primera
            # prediccion, sin quitarlos del resultado final.
            valores_reales = datos_validacion

        # --- Certeza del escenario, basada en el desempeño en validacion ---
        certeza = calcular_certeza(valores_reales, prediccion)

        # --- Prediccion del dia siguiente ---
        ultima_secuencia = scaler.transform(df[['Close']].values[-time_step:])
        ultima_secuencia = np.reshape(ultima_secuencia, (1, time_step, 1))
        precio_predicho_manana = asegurar_escalar(
            scaler.inverse_transform(modelo.predict(ultima_secuencia, verbose=0))
        )

        precio_actual = asegurar_escalar(df['Close'].iloc[-1])
        conclusion = generar_conclusion(precio_actual, precio_predicho_manana)
        diferencia_dolares = precio_predicho_manana - precio_actual
        diferencia_pct = (diferencia_dolares / precio_actual) * 100

        # ------------------------------------------------------------
        # Resumen
        # ------------------------------------------------------------
        st.subheader("Resumen")

        fila1_col1, fila1_col2, fila1_col3 = st.columns(3)
        fila1_col1.metric("Cierre de hoy", f"${precio_actual:,.2f}")
        fila1_col2.metric("Prediccion de mañana", f"${precio_predicho_manana:,.2f}")
        fila1_col3.metric(
            "Diferencia (real vs. predicción)",
            f"${diferencia_dolares:,.2f}",
            delta=f"{diferencia_pct:,.2f}%",
        )

        icono_conclusion = {"ALCISTA": "🟢", "BAJISTA": "🔴", "LATERAL": "🟡"}
        fila2_col1, fila2_col2 = st.columns(2)
        fila2_col1.metric("Tendencia", f"{icono_conclusion[conclusion]} {conclusion}")
        fila2_col2.metric(
            "Certeza estimada del escenario",
            f"{certeza['certeza_global']:.1f}%",
        )

        st.caption(
            f"Mañana se estima un precio de **${precio_predicho_manana:,.2f}**, es decir "
            f"**${diferencia_dolares:,.2f}** ({diferencia_pct:+.2f}%) respecto al cierre de hoy "
            f"(${precio_actual:,.2f})."
        )

        with st.expander("¿Como se calcula la certeza del escenario?"):
            st.markdown(
                f"""
La certeza **no es una garantia del futuro**: es una medida de que tan bien
se comporto el modelo cuando se le pusieron a prueba datos reales que
nunca vio durante el entrenamiento (el set de validacion).

- **Certeza de precio: {certeza['certeza_precio']:.1f}%** — que tan cerca
  estuvo, en promedio, la prediccion del precio real (100% menos el error
  porcentual promedio, que fue de {certeza['mape']:.2f}%).
- **Precision direccional: {certeza['precision_direccional']:.1f}%** — en
  que porcentaje de los dias el modelo acerto si el precio subiria o
  bajaria, sin importar el monto exacto.
- **Certeza global: {certeza['certeza_global']:.1f}%** — el promedio de
  las dos anteriores. Es la que se muestra como métrica principal.

Esto no constituye asesoria financiera. Los mercados dependen de muchos
factores que un modelo entrenado solo con precios historicos no captura.
                """
            )

        # ------------------------------------------------------------
        # Grafico interactivo
        # ------------------------------------------------------------
        st.subheader("Real vs. Prediccion (set de validacion)")

        fechas_validacion = df.index[-len(valores_reales):]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fechas_validacion, y=valores_reales.flatten(),
            mode='lines', name='Valor real', line=dict(color='#d62728')
        ))
        fig.add_trace(go.Scatter(
            x=fechas_validacion, y=prediccion.flatten(),
            mode='lines', name='Prediccion', line=dict(color='#1f77b4')
        ))
        # Fondo transparente + colores de texto/rejilla en gris neutro: se lee
        # bien tanto en modo claro como oscuro sin necesitar detectar el tema
        # (Streamlit no expone al servidor el tema elegido por el usuario).
        fig.update_layout(
            xaxis_title="Fecha",
            yaxis_title="Precio (USD)",
            template="simple_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#9e9e9e")),
            margin=dict(l=10, r=10, t=30, b=10),
            height=450,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9e9e9e"),
            xaxis=dict(gridcolor="rgba(128,128,128,0.2)", zerolinecolor="rgba(128,128,128,0.2)"),
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)", zerolinecolor="rgba(128,128,128,0.2)"),
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Ver datos crudos descargados"):
            st.dataframe(df.tail(50))

    except ValueError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Ocurrio un error inesperado: {e}")
else:
    st.info("Configura los parametros en el panel lateral y presiona **Ejecutar Modelo**.")