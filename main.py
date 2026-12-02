from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Cargar el modelo ya entrenado (lo crea ventas.py)
RUTA_MODELO = Path(__file__).parent / "modelo.pkl"
modelo = joblib.load(RUTA_MODELO)

app = FastAPI(
    title="API de Ventas",
    description="Predice ventas según el número de clientes (regresión lineal).",
    version="1.0.0",
)


class Entrada(BaseModel):
    clientes: float = Field(..., ge=0, examples=[12])


class Salida(BaseModel):
    clientes: float
    ventas_estimadas: float


@app.api_route("/", methods=["GET", "HEAD"])
def inicio():
    return {"mensaje": "API de ventas activa. Ve a /docs para probarla."}


@app.get("/modelo")
def info_modelo():
    return {
        "pendiente": float(modelo.coef_[0]),
        "intercepto": float(modelo.intercept_),
    }


@app.post("/predecir", response_model=Salida)
def predecir(entrada: Entrada):
    nuevo = pd.DataFrame({"clientes": [entrada.clientes]})
    pred = modelo.predict(nuevo)[0]
    return Salida(clientes=entrada.clientes, ventas_estimadas=round(float(pred), 2))
