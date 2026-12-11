"""Entrena y compara modelos sencillos para estimar propinas."""

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


TARGET = "tip"
RANDOM_STATE = 42
TEST_SIZE = 0.2


@dataclass
class ModeloPropinas:
    """Modelo lineal entrenado y los datos usados para evaluarlo."""

    regresion: LinearRegression
    columnas: tuple[str, ...]
    metricas: dict[str, float]
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    y_predicho: np.ndarray

    def predecir(self, datos: Mapping[str, float]) -> float:
        """Predice una propina a partir de las variables esperadas por el modelo."""
        fila = pd.DataFrame([{nombre: datos[nombre] for nombre in self.columnas}])
        return max(0.0, float(self.regresion.predict(fila)[0]))


def cargar_y_explorar_datos() -> pd.DataFrame:
    """Carga el dataset de Seaborn e imprime un resumen exploratorio."""
    df = sns.load_dataset("tips")

    print("=== Análisis exploratorio ===")
    print(f"Filas y columnas: {df.shape}")
    print("\nPrimeras cinco filas:")
    print(df.head())
    print("\nResumen estadístico:")
    print(df.describe(include="all"))
    print("\nValores faltantes por columna:")
    print(df.isna().sum())
    return df


def preparar_datos(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Convierte categorías en columnas numéricas y separa X de la propina."""
    datos_codificados = pd.get_dummies(df, drop_first=True)
    X = datos_codificados.drop(columns=TARGET)
    y = datos_codificados[TARGET]
    return X, y


def calcular_metricas(
    y_real: pd.Series,
    y_predicho: np.ndarray,
) -> dict[str, float]:
    """Calcula las métricas de error y ajuste."""
    return {
        "MAE": mean_absolute_error(y_real, y_predicho),
        "RMSE": np.sqrt(mean_squared_error(y_real, y_predicho)),
        "R2": r2_score(y_real, y_predicho),
    }


def entrenar_modelo(df: pd.DataFrame) -> ModeloPropinas:
    """Entrena la regresión lineal con la misma división usada por el script."""
    X, y = preparar_datos(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    regresion = LinearRegression()
    regresion.fit(X_train, y_train)
    y_predicho = regresion.predict(X_test)

    return ModeloPropinas(
        regresion=regresion,
        columnas=tuple(X.columns),
        metricas=calcular_metricas(y_test, y_predicho),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        y_predicho=y_predicho,
    )


def evaluar_modelo(
    nombre: str,
    y_real: pd.Series,
    y_predicho: np.ndarray,
) -> dict[str, float]:
    """Calcula e imprime métricas de error y ajuste."""
    metricas = calcular_metricas(y_real, y_predicho)

    print(f"\n{nombre}")
    print(f"  MAE:  ${metricas['MAE']:.2f}")
    print(f"  RMSE: ${metricas['RMSE']:.2f}")
    print(f"  R2:   {metricas['R2']:.3f}")
    return metricas


def guardar_grafica(
    y_real: pd.Series,
    y_predicho: np.ndarray,
    ruta_salida: Path,
) -> None:
    """Guarda la comparación entre propinas reales y predichas."""
    limite = max(float(y_real.max()), float(y_predicho.max()))
    figura, eje = plt.subplots(figsize=(8, 6))
    eje.scatter(y_real, y_predicho, alpha=0.7, color="#0f766e", label="Predicción")
    eje.plot([0, limite], [0, limite], "--", color="#64748b", label="Predicción perfecta")
    eje.axhline(3.0, color="#f59e0b", linestyle=":", label="Baseline ($3.00)")
    eje.set(
        title="Propina real vs. propina predicha",
        xlabel="Propina real ($)",
        ylabel="Propina predicha ($)",
    )
    eje.legend()
    figura.tight_layout()
    figura.savefig(ruta_salida, dpi=150)
    plt.close(figura)
    print(f"\nGráfica guardada en: {ruta_salida}")


def main() -> None:
    """Ejecuta el flujo completo de preparación, entrenamiento y evaluación."""
    df = cargar_y_explorar_datos()
    modelo = entrenar_modelo(df)

    # El baseline siempre predice el promedio de propinas del conjunto de entrenamiento.
    prediccion_baseline = np.full(len(modelo.y_test), modelo.y_train.mean())
    evaluar_modelo(
        "Baseline (promedio del conjunto de entrenamiento)",
        modelo.y_test,
        prediccion_baseline,
    )
    evaluar_modelo("Regresión lineal", modelo.y_test, modelo.y_predicho)

    print("\nCoeficientes aprendidos por la regresión lineal:")
    print(f"  Intercepto: {modelo.regresion.intercept_:.4f}")
    for nombre, coeficiente in zip(modelo.columnas, modelo.regresion.coef_):
        print(f"  {nombre}: {coeficiente:+.4f}")

    arbol = DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)
    arbol.fit(modelo.X_train, modelo.y_train)
    prediccion_arbol = arbol.predict(modelo.X_test)
    evaluar_modelo(
        "Árbol de decisión (profundidad máxima 3)",
        modelo.y_test,
        prediccion_arbol,
    )

    ruta_grafica = Path(__file__).resolve().parent / "real_vs_predicho.png"
    guardar_grafica(modelo.y_test, modelo.y_predicho, ruta_grafica)


if __name__ == "__main__":
    main()
