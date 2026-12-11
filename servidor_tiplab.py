"""Servidor local para conectar TipLab con el modelo de propinas."""

from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from modelo_propinas import ModeloPropinas, cargar_y_explorar_datos, entrenar_modelo


BASE_DIR = Path(__file__).resolve().parent
MAX_REQUEST_BYTES = 10_000
FEATURES = (
    "total_bill",
    "size",
    "sex_Female",
    "smoker_No",
    "day_Fri",
    "day_Sat",
    "day_Sun",
    "time_Dinner",
)


def informacion_modelo(modelo: ModeloPropinas) -> dict[str, Any]:
    """Convierte el modelo entrenado en datos serializables."""
    return {
        "intercept": float(modelo.regresion.intercept_),
        "coefficients": {
            nombre: float(coeficiente)
            for nombre, coeficiente in zip(modelo.columnas, modelo.regresion.coef_)
        },
        "metrics": {
            nombre: float(valor) for nombre, valor in modelo.metricas.items()
        },
    }


def validar_datos(datos: Any) -> dict[str, float]:
    """Valida y normaliza las variables recibidas por la API."""
    if not isinstance(datos, dict):
        raise ValueError("El cuerpo debe ser un objeto JSON.")

    faltantes = [nombre for nombre in FEATURES if nombre not in datos]
    extras = [nombre for nombre in datos if nombre not in FEATURES]
    if faltantes or extras:
        raise ValueError("Las variables recibidas no coinciden con el modelo.")

    normalizados: dict[str, float] = {}
    for nombre in FEATURES:
        valor = datos[nombre]
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise ValueError(f"{nombre} debe ser un número.")
        numero = float(valor)
        if not math.isfinite(numero):
            raise ValueError(f"{nombre} debe ser finito.")
        normalizados[nombre] = numero

    if not 5 <= normalizados["total_bill"] <= 60:
        raise ValueError("total_bill debe estar entre 5 y 60.")
    if not 1 <= normalizados["size"] <= 6:
        raise ValueError("size debe estar entre 1 y 6.")
    for nombre in FEATURES[2:]:
        if normalizados[nombre] not in (0, 1):
            raise ValueError(f"{nombre} debe ser 0 o 1.")

    return normalizados


def crear_manejador(modelo: ModeloPropinas) -> type[BaseHTTPRequestHandler]:
    """Crea el manejador HTTP con el modelo entrenado."""

    class Manejador(BaseHTTPRequestHandler):
        def _responder(
            self,
            estado: int,
            datos: bytes,
            tipo_contenido: str,
        ) -> None:
            self.send_response(estado)
            self.send_header("Content-Type", tipo_contenido)
            self.send_header("Content-Length", str(len(datos)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(datos)

        def _responder_json(self, estado: int, datos: dict[str, Any]) -> None:
            cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
            self._responder(estado, cuerpo, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            ruta = urlparse(self.path).path
            if ruta == "/":
                contenido = (BASE_DIR / "index.html").read_bytes()
                self._responder(estado=200, datos=contenido, tipo_contenido="text/html; charset=utf-8")
                return
            if ruta == "/api/modelo":
                self._responder_json(200, informacion_modelo(modelo))
                return
            self._responder_json(404, {"error": "Ruta no encontrada."})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/predecir":
                self._responder_json(404, {"error": "Ruta no encontrada."})
                return

            try:
                longitud = int(self.headers.get("Content-Length", "0"))
                if longitud <= 0 or longitud > MAX_REQUEST_BYTES:
                    raise ValueError("El cuerpo JSON es inválido.")
                datos = json.loads(self.rfile.read(longitud).decode("utf-8"))
                variables = validar_datos(datos)
                prediccion = modelo.predecir(variables)
                self._responder_json(200, {"prediction": prediccion})
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                self._responder_json(400, {"error": str(error)})

        def log_message(self, formato: str, *args: Any) -> None:
            print(f"{self.address_string()} - {formato % args}")

    return Manejador


def main() -> None:
    """Entrena el modelo y muestra la interfaz en Streamlit."""
    datos = cargar_y_explorar_datos()
    modelo = entrenar_modelo(datos)
    
    import streamlit as st
    st.title("🍽️ Predictor de Propinas — Restaurante")
    st.write("Modelo de Regresión Lineal • Dataset Tips")
    
    total_cuenta = st.number_input("Total de la cuenta ($)", min_value=0.0, step=0.5, value=20.0)
    comensales = st.slider("Número de comensales", 1, 6, 2)
    
    if st.button("Calcular Propina"):
        prediccion = modelo.predict([[total_cuenta, comensales]])[0]
        st.success(f"💵 Propina estimada: ${prediccion:.2f}")

if __name__ == "__main__":
    main()
