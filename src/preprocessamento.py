
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def criar_preprocessador(X, padronizar_numericas=True):
    """Prepara variáveis numéricas e categóricas."""

    # Identifica as colunas numéricas
    colunas_numericas = X.select_dtypes(
        include="number"
    ).columns.tolist()

    # Identifica as colunas categóricas
    colunas_categoricas = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    # Tratamento das variáveis numéricas
    etapas_numericas = [
        ("imputacao", SimpleImputer(strategy="median"))
    ]

    if padronizar_numericas:
        etapas_numericas.append(
            ("padronizacao", StandardScaler())
        )

    pipeline_numerico = Pipeline(
        steps=etapas_numericas
    )

    # Tratamento das variáveis categóricas
    pipeline_categorico = Pipeline(
        steps=[
            ("imputacao", SimpleImputer(strategy="most_frequent")),
            ("codificacao", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    # Junta os dois tratamentos
    preprocessador = ColumnTransformer(
        transformers=[
            ("numericas", pipeline_numerico, colunas_numericas),
            ("categoricas", pipeline_categorico, colunas_categoricas)
        ]
    )

    return preprocessador
