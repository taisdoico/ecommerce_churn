
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)


def identificar_colunas(X):
    """Identifica as colunas numéricas e categóricas."""

    colunas_numericas = X.select_dtypes(
        include="number"
    ).columns.tolist()

    colunas_categoricas = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    return colunas_numericas, colunas_categoricas


def criar_preprocessador_antes_smote(X):
    """Imputa valores ausentes e codifica categorias para o SMOTENC."""

    colunas_numericas, colunas_categoricas = identificar_colunas(X)

    pipeline_numerico = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="median"))
        ]
    )

    pipeline_categorico = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="most_frequent")),
            (
                "codificacao",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                )
            )
        ]
    )

    preprocessador = ColumnTransformer(
        transformers=[
            ("numericas", pipeline_numerico, colunas_numericas),
            ("categoricas", pipeline_categorico, colunas_categoricas)
        ]
    )

    quantidade_numericas = len(colunas_numericas)

    indices_categoricos = list(
        range(
            quantidade_numericas,
            quantidade_numericas + len(colunas_categoricas)
        )
    )

    return preprocessador, indices_categoricos


def criar_preprocessador_depois_smote(
    quantidade_numericas,
    quantidade_categoricas,
    padronizar_numericas=True
):
    """Codifica as categorias e padroniza as variáveis numéricas."""

    indices_numericos = list(range(quantidade_numericas))

    indices_categoricos = list(
        range(
            quantidade_numericas,
            quantidade_numericas + quantidade_categoricas
        )
    )

    etapas_numericas = []

    if padronizar_numericas:
        etapas_numericas.append(
            ("padronizacao", StandardScaler())
        )

    if etapas_numericas:
        pipeline_numerico = Pipeline(
            steps=etapas_numericas
        )
    else:
        pipeline_numerico = "passthrough"

    pipeline_categorico = Pipeline(
        steps=[
            (
                "codificacao",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessador = ColumnTransformer(
        transformers=[
            (
                "numericas",
                pipeline_numerico,
                indices_numericos
            ),
            (
                "categoricas",
                pipeline_categorico,
                indices_categoricos
            )
        ]
    )

    return preprocessador
