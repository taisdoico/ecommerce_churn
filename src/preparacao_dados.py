
import pandas as pd


def carregar_dados(caminho_arquivo):
    """Carrega a base original de clientes."""
    return pd.read_csv(caminho_arquivo)


def diagnostico_inicial(df):
    """Apresenta informações gerais sobre a base."""

    print("\n--- DIMENSÕES DA BASE ---")
    print(f"Linhas: {df.shape[0]}")
    print(f"Colunas: {df.shape[1]}")

    print("\n--- TIPOS DE DADOS ---")
    print(df.dtypes)

    print("\n--- VALORES AUSENTES ---")
    print(df.isnull().sum())

    print("\n--- REGISTROS DUPLICADOS ---")
    print(df.duplicated().sum())

    print("\n--- IDENTIFICADORES DE CLIENTES ---")
    print("Clientes únicos:", df["CustomerID"].nunique())


def analisar_valores_ausentes(df):
    """Analisa os valores ausentes da base."""

    colunas_ausentes = df.columns[df.isnull().any()]

    print("\n--- ESTATÍSTICAS DAS VARIÁVEIS NUMÉRICAS ---")
    print(df.describe().round(2))

    print("\n--- COLUNAS COM VALORES AUSENTES ---")
    print(df[colunas_ausentes].describe().T.round(2))

    print("\n--- PERCENTUAL DE AUSÊNCIAS POR CHURN ---")

    percentual_ausentes = (
        df.groupby("Churn")[colunas_ausentes]
        .apply(lambda grupo: grupo.isnull().mean() * 100)
    )

    print(percentual_ausentes.T.round(2))


def padronizar_categorias(df):
    """Padroniza categorias equivalentes."""

    df = df.copy()

    df["PreferredLoginDevice"] = df["PreferredLoginDevice"].replace({
        "Phone": "Mobile Phone"
    })

    df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace({
        "CC": "Credit Card",
        "COD": "Cash on Delivery"
    })

    return df


def mostrar_categorias(df):
    """Apresenta as categorias após a padronização."""

    colunas_categoricas = df.select_dtypes(
        include=["str", "object"]
    ).columns

    print("\n--- CATEGORIAS APÓS PADRONIZAÇÃO ---")

    for coluna in colunas_categoricas:
        print(f"\n{coluna}:")
        print(df[coluna].value_counts())


def main():

    caminho_arquivo = "data/raw/E Commerce Dataset.xlsx - E Comm.csv"

    df = carregar_dados(caminho_arquivo)

    diagnostico_inicial(df)

    analisar_valores_ausentes(df)

    df = padronizar_categorias(df)

    mostrar_categorias(df)


if __name__ == "__main__":
    main()
