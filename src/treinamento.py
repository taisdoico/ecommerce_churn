
from collections import Counter
import os
import joblib
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC

from src.preparacao_dados import main as preparar_dados
from src.divisao_dados import dividir_dados

from src.preprocessamento import (
    identificar_colunas,
    criar_preprocessador_antes_smote,
    criar_preprocessador_depois_smote
)


def criar_pipeline(X_train, modelo, padronizar_numericas):
    """Monta o fluxo completo de pré-processamento, SMOTENC e modelo."""

    colunas_numericas, colunas_categoricas = identificar_colunas(X_train)

    preprocessador_antes, indices_categoricos = (
        criar_preprocessador_antes_smote(X_train)
    )

    preprocessador_depois = criar_preprocessador_depois_smote(
        quantidade_numericas=len(colunas_numericas),
        quantidade_categoricas=len(colunas_categoricas),
        padronizar_numericas=padronizar_numericas
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessamento_antes", preprocessador_antes),
            (
                "smotenc",
                SMOTENC(
                    categorical_features=indices_categoricos,
                    random_state=42
                )
            ),
            ("preprocessamento_depois", preprocessador_depois),
            ("modelo", modelo)
        ]
    )

    return pipeline


def avaliar_modelo(nome, pipeline, X_train, y_train, X_test, y_test):
    """Treina e avalia o modelo nos dados de treino e teste."""

    print(f"\n{'=' * 60}")
    print(nome)
    print("=" * 60)

    pipeline.fit(X_train, y_train)

    previsoes_treino = pipeline.predict(X_train)
    previsoes_teste = pipeline.predict(X_test)

    resultados = {
        "Modelo": nome,
        "Acurácia treino": accuracy_score(y_train, previsoes_treino),
        "Acurácia teste": accuracy_score(y_test, previsoes_teste),
        "Precisão teste": precision_score(
            y_test, previsoes_teste, zero_division=0
        ),
        "Recall teste": recall_score(
            y_test, previsoes_teste, zero_division=0
        ),
        "F1-score teste": f1_score(
            y_test, previsoes_teste, zero_division=0
        )
    }

    print("\n--- CLASSIFICAÇÃO NO CONJUNTO DE TESTE ---")
    print(
        classification_report(
            y_test,
            previsoes_teste,
            zero_division=0
        )
    )

    print("\n--- MATRIZ DE CONFUSÃO ---")
    print(confusion_matrix(y_test, previsoes_teste))

    print("\n--- COMPARAÇÃO DE ACURÁCIA ---")
    print(f"Treino: {resultados['Acurácia treino']:.4f}")
    print(f"Teste:  {resultados['Acurácia teste']:.4f}")

    return resultados


def executar():

    print("\n=== PREPARAÇÃO DOS DADOS ===")

    X, y = preparar_dados()

    print("\n=== DIVISÃO TREINO E TESTE ===")

    X_train, X_test, y_train, y_test = dividir_dados(X, y)

    print("\n=== DISTRIBUIÇÃO ORIGINAL DAS CLASSES ===")
    print("Treino:", Counter(y_train))
    print("Teste:", Counter(y_test))

    resultados = []

    print("\n=== TREINAMENTO DOS MODELOS KNN ===")

    valores_k = [3, 5, 7, 9]

    for k in valores_k:

        modelo = KNeighborsClassifier(n_neighbors=k)

        pipeline = criar_pipeline(
            X_train,
            modelo,
            padronizar_numericas=True
        )

        resultado = avaliar_modelo(
            f"KNN - K={k}",
            pipeline,
            X_train,
            y_train,
            X_test,
            y_test
        )

        resultados.append(resultado)

        if k == 3:
            os.makedirs("models", exist_ok=True)

            joblib.dump(
                pipeline,
                "models/knn_churn.joblib"
            )

            print("\nModelo KNN K=3 salvo em models/knn_churn.joblib")

    print("\n=== TREINAMENTO DAS ÁRVORES DE DECISÃO ===")

    profundidades = [3, 5, 7, 10]

    for profundidade in profundidades:

        modelo = DecisionTreeClassifier(
            max_depth=profundidade,
            random_state=42
        )

        pipeline = criar_pipeline(
            X_train,
            modelo,
            padronizar_numericas=False
        )

        resultado = avaliar_modelo(
            f"Árvore de Decisão - Profundidade={profundidade}",
            pipeline,
            X_train,
            y_train,
            X_test,
            y_test
        )

        resultados.append(resultado)

    print("\n=== COMPARAÇÃO FINAL DOS MODELOS ===")

    tabela_resultados = pd.DataFrame(resultados)

    print(
        tabela_resultados
        .sort_values("F1-score teste", ascending=False)
        .to_string(index=False)
    )

    os.makedirs("data/processed", exist_ok=True)

    tabela_resultados.to_csv(
        "data/processed/resultados_modelos.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResultados salvos em data/processed/resultados_modelos.csv")


if __name__ == "__main__":
    executar()
