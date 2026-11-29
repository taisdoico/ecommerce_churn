
from src.preparacao_dados import main as preparar_dados
from src.divisao_dados import dividir_dados


def executar():

    print("\n=== PREPARAÇÃO DOS DADOS ===")

    X, y = preparar_dados()

    print("\n=== DIVISÃO TREINO E TESTE ===")

    X_train, X_test, y_train, y_test = dividir_dados(X, y)


if __name__ == "__main__":
    executar()

