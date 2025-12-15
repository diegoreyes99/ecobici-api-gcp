from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import pickle
import os
from fastapi.responses import HTMLResponse
from typing import Literal

app = FastAPI(
    title="Ecobici Master Project API",
    description="API para comparar modelos de ML (Regresión y Clasificación) del proyecto Ecobici."
)

# --- 1. CONFIGURACIÓN DE ARCHIVOS ---
# Asegúrate de que estos nombres coincidan EXACTAMENTE con tus archivos .pkl
FILES_CONFIG = {
    "regresion": {
        "random_forest": "reg_random_forest.pkl",
        "xgboost": "reg_xgboost.pkl",
        "linear": "reg_linear.pkl",
        "lasso": "reg_lasso.pkl",
        "ridge": "reg_ridge.pkl",
        "decision_tree": "reg_tree.pkl"
    },
    "clasificacion": {
        "random_forest": "cls_random_forest.pkl",
        "decision_tree": "cls_tree.pkl"
    },
    "otros": {
        "mapa": "mapa_folium.pkl"
    }
}

# Diccionario para mantener los modelos en memoria RAM
loaded_models = {"regresion": {}, "clasificacion": {}, "otros": {}}

@app.on_event("startup")
def load_models_startup():
    print("--- CARGANDO MODELOS EN MEMORIA ---")
    for category, algos in FILES_CONFIG.items():
        for name, filename in algos.items():
            if os.path.exists(filename):
                try:
                    with open(filename, "rb") as f:
                        loaded_models[category][name] = pickle.load(f)
                    print(f"✅ Cargado: {filename}")
                except Exception as e:
                    print(f"❌ Error cargando {filename}: {e}")
            else:
                print(f"⚠️ Archivo no encontrado: {filename}")

# --- 2. MODELOS DE DATOS (INPUTS) ---
class InputDemanda(BaseModel):
    dia_semana: int
    temperature_2m_max: float
    precipitation_sum: float
    crimenes_totales_dia: float

class InputRiesgo(BaseModel):
    dia_semana: int
    temperature_2m_max: float
    precipitation_sum: float
    lat_origen: float
    lon_origen: float

# --- 3. ENDPOINTS ---

@app.get("/")
def home():
    return {"status": "Online", "modelos_disponibles": FILES_CONFIG}

@app.post("/predict/demanda")
def predict_demanda(
    data: InputDemanda,
    algoritmo: Literal["random_forest", "xgboost", "linear", "lasso", "ridge", "decision_tree"] = Query("random_forest")
):
    if algoritmo not in loaded_models["regresion"]:
        raise HTTPException(status_code=404, detail="Modelo no cargado o archivo faltante.")

    model = loaded_models["regresion"][algoritmo]
    features = [[data.dia_semana, data.temperature_2m_max, data.precipitation_sum, data.crimenes_totales_dia]]

    try:
        pred = float(model.predict(features)[0])
        return {"algoritmo": algoritmo, "demanda_predicha": round(pred, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/riesgo")
def predict_riesgo(
    data: InputRiesgo,
    algoritmo: Literal["random_forest", "decision_tree"] = Query("random_forest")
):
    if algoritmo not in loaded_models["clasificacion"]:
        raise HTTPException(status_code=404, detail="Modelo no cargado.")

    model = loaded_models["clasificacion"][algoritmo]
    features = [[data.dia_semana, data.temperature_2m_max, data.precipitation_sum, data.lat_origen, data.lon_origen]]

    try:
        pred_label = int(model.predict(features)[0])
        labels = {0: "Bajo", 1: "Medio", 2: "Alto"}
        return {"algoritmo": algoritmo, "nivel_riesgo": labels.get(pred_label, "Desconocido"), "clase": pred_label}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ver-mapa", response_class=HTMLResponse)
def get_map():
    if "mapa" in loaded_models["otros"]:
        return loaded_models["otros"]["mapa"].get_root().render()
    return "<h1>Mapa no disponible</h1>"
