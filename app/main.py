
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

from app.schemas import ClienteEntrada, PrevisaoSaida


# Inicialização da API
app = FastAPI(
    title="API de Previsão de Churn",
    description="API para identificar clientes com risco de cancelamento.",
    version="1.0.0"
)


# Caminho do modelo treinado
CAMINHO_MODELO = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "knn_churn.joblib"
)


# Carregamento do modelo
modelo = None

if CAMINHO_MODELO.exists():
    modelo = joblib.load(CAMINHO_MODELO)


@app.get("/")
def inicio():
    """Apresenta informações iniciais da API."""

    return {
        "mensagem": "API de Previsão de Churn",
        "documentacao": "/docs"
    }


@app.get("/health")
def verificar_status():
    """Verifica se a API e o modelo estão disponíveis."""

    return {
        "api": "online",
        "modelo_carregado": modelo is not None
    }


@app.post("/prever", response_model=PrevisaoSaida)
def prever_churn(cliente: ClienteEntrada):
    """Recebe os dados de um cliente e retorna a previsão de churn."""

    if modelo is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não encontrado. Verifique a pasta models."
        )

    # Converte os dados recebidos em dicionário
    dados = cliente.model_dump()

    # Padronização das categorias conforme o treinamento
    dados["PreferredLoginDevice"] = {
        "Phone": "Mobile Phone"
    }.get(
        dados["PreferredLoginDevice"],
        dados["PreferredLoginDevice"]
    )

    dados["PreferredPaymentMode"] = {
        "CC": "Credit Card",
        "COD": "Cash on Delivery"
    }.get(
        dados["PreferredPaymentMode"],
        dados["PreferredPaymentMode"]
    )

    # Criação da variável utilizada no treinamento
    if dados["OrderCount"] is None:
        dados["cashback_por_pedido"] = None
    else:
        dados["cashback_por_pedido"] = (
            dados["CashbackAmount"] / dados["OrderCount"]
        )

    # Organiza os dados em DataFrame
    dados_cliente = pd.DataFrame([dados])

    # Realiza a previsão
    previsao = int(modelo.predict(dados_cliente)[0])

    classificacao = (
        "Risco de churn"
        if previsao == 1
        else "Sem indicação de churn"
    )

    return PrevisaoSaida(
        previsao_churn=previsao,
        classificacao=classificacao
    )
