import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from smolagents import CodeAgent, InferenceClientModel, tool

#Token
os.environ["HF_TOKEN"] = "Token Hugging face"

# Bases de datos
BASE_DE_DATOS_PEDIDOS = {
    "PEDIDO-1024": {"estado": "En camino","fecha_entrega": "25 de Mayo", "total": "$45.00"},
    "PEDIDO-9981": {"estado": "Entregado", "fecha_entrega": "18 de Mayo", "total": "$120.00"},
    "PEDIDO-5542": {"estado": "Procesando en almacén", "fecha_entrega": "29 de Mayo", "total": "$15.50"},
}

#Herramientas Agente
@tool
def consultar_estado_pedido(id_pedido: str) -> str:
    """
    Busca en el sistema de la tienda el estado actual de un pedido utilizando su ID.

    Args:
        id_pedido: El código único del pedido (ej. 'PEDIDO-1024').
    """
    pedido = BASE_DE_DATOS_PEDIDOS.get(id_pedido.upper())
    if pedido:
        return (
            f"El pedido {id_pedido} está {pedido['estado']}, "
            f"con fecha estimada {pedido['fecha_entrega']} y total {pedido['total']}"
        )
    return f"PEDIDO_NO_ENCONTRADO: No tengo información sobre el pedido {id_pedido}. Es posible que el código del pedido sea incorrecto o que no esté registrado en nuestro sistema."


@tool
def politicas_de_devolucion() -> str:
    """
    Devuelve las reglas y políticas oficiales de la tienda para devoluciones de productos.
    """
    return (
        "Puede hacer devoluciones gratis dentro de los primeros 15 días tras recibir "
        "el producto, siempre que esté en su empaque original"
    )


#Modelo
model = InferenceClientModel(
    model_id="Qwen/Qwen2.5-72B-Instruct",
    token=os.environ["HF_TOKEN"],
)
#Agente
agente = CodeAgent(
    tools=[consultar_estado_pedido, politicas_de_devolucion],
    model=model,
)

#FastAPI
app = FastAPI(title="Chatbot de Soporte")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


app.mount("/static", StaticFiles(directory="."), name="static")


class Mensaje(BaseModel):
    consulta: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/chat")
def chat(mensaje: Mensaje):
    try:
        respuesta = agente.run(mensaje.consulta)
        return {"respuesta": respuesta, "error": None}
    except Exception as e:
        return {"respuesta": None, "error": str(e)}


