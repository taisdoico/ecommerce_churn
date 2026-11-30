# E-commerce Churn — Previsão de Cancelamento de Clientes

**Curso:** Integração de IA com Dados (Machine Learning) — SENAI
**Autora:** Taís Cristina Tagliani Doico

## 1. Sobre o projeto

Projeto de análise de dados e Machine Learning desenvolvido como parte do curso de aperfeiçoamento Integração de IA com Dados.

O objetivo é analisar dados de clientes de um e-commerce, identificar padrões associados ao cancelamento (*churn*) e desenvolver modelos capazes de prever clientes com maior risco de abandono.

Além da construção e avaliação dos modelos, foi desenvolvida uma API com FastAPI para disponibilizar previsões de churn.

## 2. Problema de negócio

A perda de clientes representa um desafio para empresas de comércio eletrônico, pois pode impactar o faturamento e aumentar os custos de aquisição de novos consumidores.

Identificar antecipadamente clientes com maior probabilidade de cancelamento pode ajudar a empresa a desenvolver estratégias de retenção mais eficientes, como campanhas direcionadas e ofertas personalizadas.

## 3. Objetivo

Desenvolver e comparar modelos de Machine Learning para prever o cancelamento de clientes, avaliar seu desempenho e disponibilizar o modelo selecionado por meio de uma API.

A proposta é apoiar decisões de retenção, identificando consumidores que possam necessitar de ações preventivas.

## 4. Tecnologias e ferramentas

- Python 3.12
- Pandas e NumPy
- Matplotlib e Seaborn
- Scikit-learn
- Imbalanced-learn
- FastAPI e Pydantic
- Joblib
- Uvicorn
- Git e GitHub
- Visual Studio Code

## 5. Base de dados

A base utilizada contém **5.630 registros e 20 colunas**, com informações sobre comportamento, satisfação, compras e características dos clientes.

A variável `Churn` representa o cancelamento:

- `0`: cliente não cancelou.
- `1`: cliente cancelou.

A coluna `CustomerID` foi utilizada como identificador e retirada das variáveis preditoras.

### Distribuição da variável-alvo

| Classificação | Quantidade | Percentual |
| --------------- | ---------: | ---------: |
| Sem churn       |      4.682 |     83,16% |
| Com churn       |        948 |     16,84% |

A distribuição demonstra desequilíbrio entre as classes, justificando a utilização de uma técnica de balanceamento durante o treinamento.

## 6. Análise exploratória dos dados (EDA)

A análise exploratória contemplou:

- Dimensões e tipos das variáveis.
- Identificação de valores ausentes.
- Verificação de registros duplicados.
- Distribuição da variável-alvo.
- Distribuições de variáveis numéricas.
- Correlações entre variáveis.
- Relações entre características dos clientes e churn.
- Análise estatística de possíveis valores extremos.

### Valores ausentes

Foram identificados valores ausentes nas seguintes variáveis:

| Variável                   | Quantidade |
| --------------------------- | ---------: |
| Tenure                      |        264 |
| WarehouseToHome             |        251 |
| HourSpendOnApp              |        255 |
| OrderAmountHikeFromlastYear |        265 |
| CouponUsed                  |        256 |
| OrderCount                  |        258 |
| DaySinceLastOrder           |        307 |

Não foram encontrados registros duplicados, e o identificador `CustomerID` apresentou valores únicos.

Os valores ausentes foram tratados no pipeline de pré-processamento, utilizando mediana para variáveis numéricas e moda para variáveis categóricas.

### Principais observações

A análise de correlação identificou associações entre algumas variáveis e churn, com destaque para:

- `Tenure`: correlação negativa de aproximadamente -0,35.
- `Complain`: correlação positiva de aproximadamente 0,25.
- `DaySinceLastOrder`: correlação negativa de aproximadamente -0,16.
- `CashbackAmount`: correlação negativa de aproximadamente -0,15.

Essas associações indicam relações observadas na base, não necessariamente relações de causa e efeito.

### Análise de outliers

Foi utilizado o método IQR (Intervalo Interquartil) para identificar possíveis valores extremos.

Os limites foram calculados pelas fórmulas:

- Limite inferior = Q1 − 1,5 × IQR
- Limite superior = Q3 + 1,5 × IQR

Resultados da análise:

| Variável                   | Possíveis outliers |
| --------------------------- | ------------------: |
| Tenure                      |                   4 |
| WarehouseToHome             |                   2 |
| HourSpendOnApp              |                   6 |
| OrderAmountHikeFromlastYear |                  33 |
| CouponUsed                  |                 629 |
| OrderCount                  |                 703 |
| DaySinceLastOrder           |                  62 |
| CashbackAmount              |                 447 |

Os valores identificados não foram removidos automaticamente. A decisão foi mantê-los, pois valores extremos podem representar comportamentos reais dos clientes e não necessariamente erros de registro. A exclusão indiscriminada poderia eliminar informações relevantes para a análise.

### Gráficos da análise exploratória

Os gráficos a seguir apresentam os principais resultados da análise exploratória dos dados.

<p align="center">
  <img src="docs/imagens/grafico_01_distribuicao_churn.png" width="48%" alt="Distribuição de Churn"/>
  <img src="docs/imagens/grafico_02_distribuicao_tenure.png" width="48%" alt="Distribuição de Tenure"/>
</p>

<p align="center">
  <img src="docs/imagens/grafico_03_matriz_correlacao.png" width="48%" alt="Matriz de correlação"/>
  <img src="docs/imagens/grafico_04_reclamacoes_churn.png" width="48%" alt="Reclamações por Churn"/>
</p>

<p align="center">
  <img src="docs/imagens/grafico_05_satisfacao_churn.png" width="48%" alt="Satisfação por Churn"/>
  <img src="docs/imagens/grafico_06_dispersao_pedidos_cashback.png" width="48%" alt="Dispersão entre pedidos e cashback"/>
</p>

## 7. Preparação dos dados e engenharia de atributos

Foram realizadas as seguintes etapas:

- Padronização de categorias.
- Tratamento de valores ausentes por imputação.
- Separação das variáveis preditoras (`X`) e da variável-alvo (`y`).
- Criação de uma nova variável para enriquecer a análise.

### Nova variável: cashback_por_pedido

Foi criada a variável:

`cashback_por_pedido = CashbackAmount / OrderCount`

Ela representa o valor médio de cashback por pedido e busca acrescentar informação sobre o comportamento de compra dos clientes.

O cálculo foi implementado na função reutilizável `criar_variaveis()`, em `src/preparacao_dados.py`, e utilizado também pela API.

### Divisão dos dados e prevenção de vazamento

Os dados foram divididos em:

- 80% para treinamento.
- 20% para teste.

Foi utilizada estratificação (`stratify=y`) para preservar a proporção das classes nos dois conjuntos, além de `random_state=42` para reprodutibilidade.

O pré-processamento e o balanceamento foram organizados em um pipeline, evitando que informações do conjunto de teste fossem utilizadas no treinamento.

## 8. Pré-processamento e balanceamento

Foi utilizado `ColumnTransformer` para organizar o tratamento das variáveis numéricas e categóricas.

**Antes do SMOTENC:**

- Variáveis numéricas: imputação pela mediana.
- Variáveis categóricas: imputação pela moda e codificação com OrdinalEncoder.

**Balanceamento:**

Foi utilizado SMOTENC para lidar com o desequilíbrio entre as classes, aplicado somente aos dados de treinamento e dentro do pipeline.

**Após o SMOTENC:**

- Variáveis categóricas: OneHotEncoder.
- Variáveis numéricas do KNN: padronização com StandardScaler.
- Árvore de Decisão: sem necessidade de padronização numérica.

## 9. Modelagem e avaliação

Foram desenvolvidos e comparados oito modelos de classificação.

**K-Nearest Neighbors (KNN):**

- K = 3
- K = 5
- K = 7
- K = 9

**Árvore de Decisão (Decision Tree):**

- Profundidade = 3
- Profundidade = 5
- Profundidade = 7
- Profundidade = 10

### Resultados dos modelos

| Modelo                  | Acurácia teste | Precisão | Recall | F1-score |
| ----------------------- | --------------: | --------: | -----: | -------: |
| KNN K=3                 |          89,52% |    62,77% | 93,16% |   75,00% |
| KNN K=5                 |          87,57% |    58,17% | 93,68% |   71,77% |
| KNN K=7                 |          83,57% |    50,74% | 90,53% |   65,03% |
| KNN K=9                 |          82,50% |    49,00% | 90,53% |   63,59% |
| Árvore profundidade 3  |          84,28% |    52,97% | 61,05% |   56,72% |
| Árvore profundidade 5  |          83,57% |    50,92% | 72,63% |   59,87% |
| Árvore profundidade 7  |          86,50% |    57,72% | 74,74% |   65,14% |
| Árvore profundidade 10 |          91,12% |    72,06% | 77,37% |   74,62% |

### Diagnóstico de overfitting

Foi realizada a comparação entre a acurácia de treinamento e a acurácia de teste.

| Modelo                  | Acurácia treino | Acurácia teste | Diferença |
| ----------------------- | ---------------: | --------------: | ---------: |
| KNN K=3                 |           98,07% |          89,52% |  8,55 p.p. |
| KNN K=5                 |           93,41% |          87,57% |  5,84 p.p. |
| KNN K=7                 |           91,36% |          83,57% |  7,79 p.p. |
| KNN K=9                 |           88,70% |          82,50% |  6,19 p.p. |
| Árvore profundidade 3  |           84,81% |          84,28% |  0,53 p.p. |
| Árvore profundidade 5  |           85,28% |          83,57% |  1,71 p.p. |
| Árvore profundidade 7  |           89,72% |          86,50% |  3,22 p.p. |
| Árvore profundidade 10 |           95,40% |          91,12% |  4,29 p.p. |

O KNN K=3 apresentou a maior diferença entre treino e teste, indicando maior tendência ao overfitting entre os modelos avaliados.

A Árvore de Decisão com profundidade 3 apresentou a menor diferença, mas seu desempenho em algumas métricas foi inferior.

A Árvore de Decisão com profundidade 10 apresentou maior acurácia e precisão. Entretanto, o KNN K=3 apresentou recall elevado (93,16%) e o melhor F1-score entre os modelos avaliados.

A análise demonstra a importância de considerar tanto o desempenho quanto a capacidade de generalização dos modelos.

### Matrizes de confusão e escolha do modelo

A matriz de confusão do KNN K=3 apresentou:

| Classificação            | Quantidade |
| -------------------------- | ---------: |
| Verdadeiros negativos (TN) |        831 |
| Falsos positivos (FP)      |        105 |
| Falsos negativos (FN)      |         13 |
| Verdadeiros positivos (TP) |        177 |

A Árvore de Decisão com profundidade 10 apresentou:

| Classificação            | Quantidade |
| -------------------------- | ---------: |
| Verdadeiros negativos (TN) |        879 |
| Falsos positivos (FP)      |         57 |
| Falsos negativos (FN)      |         43 |
| Verdadeiros positivos (TP) |        147 |

**Interpretação para o negócio:**

- Falsos positivos: clientes classificados como risco de churn que não cancelariam. Podem gerar contatos e ofertas de retenção desnecessários.
- Falsos negativos: clientes que realmente cancelaram, mas não foram identificados pelo modelo. Representam oportunidades de retenção perdidas.

A Árvore de Decisão com profundidade 10 apresentou maior acurácia e precisão. Entretanto, o KNN K=3 apresentou recall elevado (93,16%) e o melhor F1-score entre os modelos avaliados.

O **KNN K=3 foi selecionado como modelo principal da API**, priorizando a identificação de clientes com possibilidade de cancelamento e reduzindo a quantidade de falsos negativos.

Essa escolha envolve uma troca: o KNN K=3 apresenta mais falsos positivos do que a Árvore de Decisão com profundidade 10. Em uma aplicação comercial, a decisão sobre campanhas de retenção deve considerar o custo dos contatos e das ofertas, além do valor dos clientes.

O limiar de decisão padrão do classificador foi mantido, sem otimização específica de threshold. Essa análise poderá ser aprofundada em trabalhos futuros.

## 10. API de previsão de churn

Foi desenvolvida uma API utilizando FastAPI e Pydantic para disponibilizar o modelo treinado.

O modelo selecionado é salvo em:

`models/knn_churn.joblib`

### Endpoints disponíveis

| Método | Endpoint     | Função                                                     |
| ------- | ------------ | ------------------------------------------------------------ |
| GET     | `/`        | Apresenta informações iniciais da API                      |
| GET     | `/health`  | Verifica o funcionamento da API e o carregamento do modelo   |
| POST    | `/predict` | Recebe os dados de um cliente e retorna a previsão de churn |

A API utiliza modelos Pydantic para validar os dados de entrada e estruturar a resposta.

### Exemplo de resposta

```json
{
  "previsao_churn": 0,
  "classificacao": "Sem indicação de churn"
}
```

A API foi testada com sucesso no Swagger, retornando HTTP 200 nos endpoints de saúde e previsão.

### Como executar a API

**1. Clonar o repositório**

```bash
git clone https://github.com/taisdoico/ecommerce_churn.git
cd ecommerce_churn
```

**2. Criar o ambiente virtual**

```bash
python -m venv .venv
```

**3. Ativar o ambiente virtual no Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**4. Instalar as dependências**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**5. Executar a API**

Verifique se o arquivo do modelo está disponível em `models/knn_churn.joblib`. Depois execute:

```bash
uvicorn app.main:app --reload
```

**6. Acessar a documentação interativa**

Abra no navegador:

http://127.0.0.1:8000/docs

Na documentação Swagger é possível consultar os endpoints e testar a previsão de churn.

### Como executar o treinamento

Para reproduzir o treinamento, disponibilize o arquivo CSV original em:

`data/raw/E Commerce Dataset.xlsx - E Comm.csv`

Em seguida, execute:

```bash
python -m src.treinamento
```

Os resultados da comparação serão gerados em `data/processed/resultados_modelos.csv`, e o modelo KNN K=3 será salvo em `models/knn_churn.joblib`.

**Observação:** os arquivos de dados originais e processados são excluídos do versionamento pelo `.gitignore`. Portanto, precisam estar disponíveis localmente para reproduzir a análise e o treinamento.

## 11. Estrutura do projeto

```text
ecommerce_churn/
│
├── app/                 # API FastAPI e schemas Pydantic
├── data/                # Dados originais e processados
├── docs/                # Documentação, gráficos e diagramas
├── models/              # Modelo treinado
├── notebooks/           # Espaço reservado para notebooks
├── src/                 # Scripts de análise, preparação e treinamento
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 12. Fluxo do projeto

![Diagrama do fluxo do projeto](docs/imagens/pipeline_churn_ecommerce.png)

O diagrama apresenta as principais etapas, desde a base de dados e análise exploratória até a preparação, treinamento, avaliação, seleção do modelo e disponibilização da API.

## 13. Conclusão

O desenvolvimento do projeto permitiu percorrer as principais etapas de um fluxo de análise de dados e Machine Learning, desde a exploração e preparação da base até o treinamento, avaliação e disponibilização de um modelo por meio de uma API.

A comparação entre KNN e Árvore de Decisão demonstrou que a escolha do modelo depende não apenas da acurácia, mas também da capacidade de identificar clientes com risco de cancelamento.

Embora a Árvore de Decisão com profundidade 10 tenha apresentado maior acurácia, o KNN K=3 foi selecionado por apresentar o melhor F1-score (75,00%) e elevado recall (93,16%), priorizando a identificação de clientes com potencial de cancelamento.

A API desenvolvida permite receber informações de clientes e retornar uma classificação de risco de churn, possibilitando que essas informações sejam utilizadas como apoio à tomada de decisão.

Com base nos resultados, a empresa pode direcionar ações de retenção, priorizando o contato com clientes identificados com maior risco de cancelamento, investigando reclamações e desenvolvendo ações de relacionamento, como ofertas e benefícios personalizados.

Dessa forma, o projeto demonstra como técnicas de análise de dados e Machine Learning podem transformar dados em informações úteis para apoiar decisões de negócio e contribuir para estratégias de retenção de clientes. A efetividade dessas ações deverá ser avaliada por meio do acompanhamento dos resultados após sua implementação.
