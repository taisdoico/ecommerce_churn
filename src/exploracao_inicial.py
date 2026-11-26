
import pandas as pd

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
