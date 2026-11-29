
from typing import Optional

from pydantic import BaseModel, Field


class ClienteEntrada(BaseModel):
    """Dados de entrada para previsão de churn."""

    Tenure: Optional[float] = Field(default=None, ge=0)
    PreferredLoginDevice: str
    CityTier: int = Field(ge=1, le=3)
    WarehouseToHome: Optional[float] = Field(default=None, ge=0)
    PreferredPaymentMode: str
    Gender: str
    HourSpendOnApp: Optional[float] = Field(default=None, ge=0)
    NumberOfDeviceRegistered: int = Field(ge=0)
    PreferedOrderCat: str
    SatisfactionScore: int = Field(ge=1, le=5)
    MaritalStatus: str
    NumberOfAddress: int = Field(ge=0)
    Complain: int = Field(ge=0, le=1)
    OrderAmountHikeFromlastYear: Optional[float] = Field(default=None, ge=0)
    CouponUsed: Optional[float] = Field(default=None, ge=0)
    OrderCount: Optional[float] = Field(default=None, gt=0)
    DaySinceLastOrder: Optional[float] = Field(default=None, ge=0)
    CashbackAmount: float = Field(ge=0)


class PrevisaoSaida(BaseModel):
    """Resultado da previsão de churn."""

    previsao_churn: int
    classificacao: str
