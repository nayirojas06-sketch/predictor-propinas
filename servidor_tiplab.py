def main() -> None:
    """Entrena el modelo y muestra la interfaz en Streamlit."""
    import streamlit as st
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    
    st.title("🍽️ Predictor de Propinas — Restaurante")
    st.write("Modelo de Regresión Lineal • Dataset Tips")
    
    # Cargar datos directamente desde seaborn
    import seaborn as sns
    datos = sns.load_dataset('tips')
    
    # Preparar los datos
    X = datos[['total_bill', 'size']]
    y = datos['tip']
    
    # Entrenar el modelo
    modelo = LinearRegression()
    modelo.fit(X, y)
    
    # Interfaz de usuario
    total_cuenta = st.number_input("Total de la cuenta ($)", min_value=0.0, step=0.5, value=20.0)
    comensales = st.slider("Número de comensales", 1, 6, 2)
    
    if st.button("Calcular Propina"):
        entrada = pd.DataFrame([[total_cuenta, comensales]], columns=['total_bill', 'size'])
        prediccion = modelo.predict(entrada)[0]
        st.success(f"💵 Propina estimada: ${prediccion:.2f}")

if __name__ == "__main__":
    main()
