
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Caminho da base de dados original
caminho = "data/raw/E Commerce Dataset.xlsx - E Comm.csv"

# Leitura do arquivo CSV
df = pd.read_csv(caminho)

# Exibe as primeiras linhas
print("PRIMEIRAS 5 LINHAS:")
print(df.head())

# Exibe as dimensões da base
print("\nDIMENSÕES DA BASE:")
print(df.shape)

# Exibe os nomes das colunas
print("\nCOLUNAS:")
print(df.columns.tolist())


# Informações gerais da base
print("\nINFORMAÇÕES DA BASE:")
df.info()

# Quantidade de valores ausentes por coluna
print("\nVALORES AUSENTES:")
print(df.isnull().sum())

# Estatísticas descritivas
print("\nESTATÍSTICAS DESCRITIVAS:")
print(df.describe())

# Distribuição da variável alvo Churn
print("\nDISTRIBUIÇÃO DO CHURN:")
print(df["Churn"].value_counts())

print("\nPERCENTUAL DO CHURN:")
print(df["Churn"].value_counts(normalize=True) * 100)


# Gráfico da distribuição do Churn (Gráfico 1)
df["Churn"].value_counts().sort_index().plot(
    kind="bar",
    color=["steelblue", "salmon"]
)

plt.title("Distribuição de Clientes por Churn")
plt.xlabel("Churn (0 = Não cancelou | 1 = Cancelou)")
plt.ylabel("Quantidade de clientes")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("docs/imagens/grafico_01_distribuicao_churn.png")
print("Gráfico 1 salvo com sucesso!")
plt.show()

# Histograma do tempo de relacionamento dos clientes (Gráfico 2)
plt.figure(figsize=(8, 5))

df["Tenure"].hist(
    bins=20,
    edgecolor="black",
    color="skyblue"
)

plt.title("Distribuição do Tempo de Relacionamento dos Clientes")
plt.xlabel("Tenure (tempo de relacionamento)")
plt.ylabel("Quantidade de clientes")
plt.tight_layout()
plt.savefig("docs/imagens/grafico_02_distribuicao_tenure.png")
print("Gráfico 2 salvo com sucesso!")
plt.show()

# Matriz de correlação entre variáveis numéricas (Gráfico 3)
plt.figure(figsize=(12, 8))

correlacao = df.select_dtypes(include="number").corr()

sns.heatmap(
    correlacao,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Matriz de Correlação das Variáveis Numéricas")
plt.tight_layout()
plt.savefig("docs/imagens/grafico_03_matriz_correlacao.png")
print("Gráfico 3 salvo com sucesso!")
plt.show()

# Relação entre reclamações e cancelamento (Gráfico 4)
tabela_complain = pd.crosstab(
    df["Complain"],
    df["Churn"],
    normalize="index"
) * 100

tabela_complain.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5),
    color=["steelblue", "salmon"]
)

plt.title("Percentual de Churn por Reclamações")
plt.xlabel("Reclamação (0 = Não | 1 = Sim)")
plt.ylabel("Percentual de clientes (%)")
plt.legend(["Não cancelou", "Cancelou"], title="Churn")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("docs/imagens/grafico_04_reclamacoes_churn.png")
print("Gráfico 4 salvo com sucesso!")
plt.show()

# Relação entre satisfação e cancelamento (Gráfico 5)
tabela_satisfacao = pd.crosstab(
    df["SatisfactionScore"],
    df["Churn"],
    normalize="index"
) * 100

tabela_satisfacao.plot(
    kind="bar",
    stacked=True,
    figsize=(9, 5),
    color=["steelblue", "salmon"]
)

plt.title("Percentual de Churn por Nível de Satisfação")
plt.xlabel("Pontuação de satisfação")
plt.ylabel("Percentual de clientes (%)")
plt.legend(["Não cancelou", "Cancelou"], title="Churn")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("docs/imagens/grafico_05_satisfacao_churn.png")
print("Gráfico 5 salvo com sucesso!")
plt.show()


# Os possíveis outliers foram identificados pelo método IQR.
# Após a análise, optou-se por mantê-los, pois valores extremos
# podem representar comportamentos reais dos clientes e não
# necessariamente erros de registro.
# A exclusão automática poderia eliminar informações relevantes.

# Análise de outliers com método IQR

colunas_outliers = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount"
]

print("\nANÁLISE DE OUTLIERS PELO MÉTODO IQR:")

for coluna in colunas_outliers:
    Q1 = df[coluna].quantile(0.25)
    Q3 = df[coluna].quantile(0.75)
    IQR = Q3 - Q1

    limite_inferior = Q1 - 1.5 * IQR
    limite_superior = Q3 + 1.5 * IQR

    outliers = df[
        (df[coluna] < limite_inferior) |
        (df[coluna] > limite_superior)
    ]

    print(f"\n{coluna}")
    print(f"Quantidade de possíveis outliers: {len(outliers)}")
    print(f"Limite inferior: {limite_inferior:.2f}")
    print(f"Limite superior: {limite_superior:.2f}")



# Gráfico de dispersão: quantidade de pedidos x cashback

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="OrderCount",
    y="CashbackAmount",
    hue="Churn",
    palette={0: "steelblue", 1: "salmon"},
    alpha=0.65
)

plt.title("Relação entre Quantidade de Pedidos e Cashback por Churn")
plt.xlabel("Quantidade de pedidos")
plt.ylabel("Valor de cashback")
plt.legend(title="Churn", labels=["Não cancelou", "Cancelou"])
plt.tight_layout()

plt.savefig(
    "docs/imagens/grafico_06_dispersao_pedidos_cashback.png"
)

print("Gráfico de dispersão salvo com sucesso!")
plt.show()

