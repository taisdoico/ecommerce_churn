
import pandas as pd


def main():
    caminho = "data/processed/resultados_modelos.csv"

    print("\n=== ANÁLISE DOS RESULTADOS DOS MODELOS ===")

    df = pd.read_csv(caminho)

    print("\n--- RESULTADOS DOS MODELOS ---")
    print(df.to_string(index=False))

    print("\nQuantidade de modelos avaliados:", len(df))

        # Compara a acurácia de treino e teste
    print("\n=== ANÁLISE DE OVERFITTING ===")

    comparacao = df[
        ["Modelo", "Acurácia treino", "Acurácia teste"]
    ].copy()

    comparacao["Diferença treino-teste"] = (
        comparacao["Acurácia treino"] - comparacao["Acurácia teste"]
    )

    comparacao = comparacao.sort_values(
        by="Diferença treino-teste"
    )

    for coluna in [
        "Acurácia treino",
        "Acurácia teste",
        "Diferença treino-teste"
    ]:
        comparacao[coluna] = comparacao[coluna].map(
            lambda valor: f"{valor:.2%}"
        )

    print(comparacao.to_string(index=False))

    # Identifica o melhor modelo em cada métrica
    metricas = [
        "Acurácia teste",
        "Precisão teste",
        "Recall teste",
        "F1-score teste"
    ]

    print("\n=== MELHOR MODELO POR MÉTRICA ===")

    for metrica in metricas:
        melhor = df.loc[df[metrica].idxmax()]

        print(f"\n{metrica}:")
        print("Modelo:", melhor["Modelo"])
        print(f"Resultado: {melhor[metrica]:.2%}")


if __name__ == "__main__":
    main()

