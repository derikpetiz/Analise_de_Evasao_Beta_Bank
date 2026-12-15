# 📌 Previsão de Churn de Clientes — Beta Bank

> **Result:** Random Forest captured 67% of customers who would leave (recall), with 0.86 AUC-ROC, F1 0.63 and 59% precision on 2,000 test customers. In business terms: two out of three at-risk customers flagged early enough for a retention action, at the cost of some false alarms.

**Live demo:** https://nabi8gbzktxrn4ziypxzax.streamlit.app/

![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?style=for-the-badge&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas)
![Status](https://img.shields.io/badge/Status-Conclu%C3%ADdo-brightgreen?style=for-the-badge)

## 1. Apresentação e Contexto
O **Beta Bank** vem enfrentando a perda gradual de seus clientes mês a mês. Estudos de mercado no setor bancário demonstram que a retenção de clientes ativos é significativamente mais barata e rentável do que a aquisição de novos clientes (redução do CAC – Custo de Aquisição de Clientes).

Este projeto desenvolve uma solução preditiva de **Aprendizado de Máquina Supervisionado (Classificação Binária)** capaz de sinalizar antecipadamente quais clientes têm alta probabilidade de encerrar suas contas na instituição, viabilizando estratégias preventivas e direcionadas de retenção.

---

## 2. Descrição do Problema de Negócio
A rotatividade de clientes (*churn*) impacta diretamente o faturamento, a margem operacional e a sustentabilidade financeira do banco. Para mitigar o problema de forma proativa, a equipe de CRM precisa identificar os perfis com maior risco de saída antes do cancelamento efetivo.

* **Desafio Técnico:** A base histórica apresenta um **desequilíbrio expressivo de classes** na proporção de **4:1** (~79,6% de clientes mantidos vs. ~20,4% de clientes em churn). Um classificador ingênuo que preveja apenas a permanência atingiria quase 80% de acurácia, mas falharia completamente no objetivo de negócio.
* **Solução:** Implementação de pipeline rigoroso sem vazamento de dados (*data leakage*), comparação de três técnicas de tratamento de desequilíbrio e otimização de hiperparâmetros focada na maximização do **$F_1$-score**.

---

## 3. Objetivo
* **Objetivo de Negócio:** Prever com precisão se um cliente deixará o banco em breve, permitindo campanhas preventivas de fidelização.
* **Objetivo Técnico:** Construir e validar algoritmos de classificação atingindo **$F_1$-score $\ge 0.59$** no conjunto de teste final.
* **Métricas Complementares:** Avaliar a curva ROC e calcular a métrica **AUC-ROC** para mensurar o poder de discriminação do modelo.

---

## 4. Tecnologias Utilizadas
* **Linguagem:** Python 3.x
* **Análise e Manipulação de Dados:** Pandas, NumPy
* **Visualização de Dados:** Matplotlib, Seaborn
* **Machine Learning & Pré-processamento:** Scikit-learn (`StandardScaler`, `train_test_split`, `DecisionTreeClassifier`, `RandomForestClassifier`, `LogisticRegression`)
* **Técnicas de Balanceamento de Classe:** Ponderação de Pesos (`class_weight='balanced'`), Sobreamostragem (*Upsampling*) e Subamostragem (*Downsampling*)
* **Ambiente de Desenvolvimento:** Jupyter Notebook / VS Code

---

## 5. Metodologia e Estrutura do Projeto

1. **Preparação e Engenharia de Dados:**
   * Remoção de identificadores únicos sem valor preditivo (`RowNumber`, `CustomerId`, `Surname`).
   * Codificação de variáveis categóricas (`Geography`, `Gender`) via *One-Hot Encoding* (`drop_first=True`).
   * Divisão estratificada (`stratify=y`) em **60% Treino / 20% Validação / 20% Teste**.
   * Imputação dos 909 valores nulos de `Tenure` utilizando a **mediana exclusiva do conjunto de treino** (5.0 anos), para evitar vazamento de dados.
   * Escalonamento das variáveis numéricas com `StandardScaler` ajustado apenas nos dados de treino.

2. **Modelagem Baseline (Sem Balanceamento):**
   * Treinamento inicial de Árvore de Decisão, Floresta Aleatória e Regressão Logística.
   * Diagnóstico do colapso da métrica *Recall* (~50% dos clientes que saem não eram detectados).

3. **Tratamento do Desequilíbrio de Classes:**
   * Comparação experimental das três estratégias (`class_weight='balanced'`, *Upsampling* e *Downsampling*) utilizando o conjunto de validação.

4. **Otimização de Hiperparâmetros:**
   * Busca em grade manual variando parâmetros como `max_depth`, `n_estimators`, `min_samples_leaf` e `min_samples_split`.

5. **Validação Final:**
   * Avaliação cega do modelo campeão no conjunto de Teste (20%), nunca visto durante o treinamento ou a calibração do limiar.

---

## 6. Resultados e Discussão

### 6.1. Diagnóstico Inicial (Modelos Base)
Sem o tratamento do desequilíbrio de classes, os modelos apresentaram viés em favor da classe majoritária. A Regressão Logística obteve um *Recall* de apenas **19%** (detectando somente 76 de 407 clientes que saíram), enquanto a Floresta Aleatória base alcançou $F_1$-score de **0,577** no teste.

### 6.2. Comparação de Técnicas de Balanceamento (Validação)
| Técnica de Balanceamento | Modelo Campeão | $F_1$-Score (Validação) | Comportamento |
| :--- | :--- | :---: | :--- |
| **Ponderação de Pesos (`class_weight`)** | Random Forest | **0,626** | Equilíbrio superior entre Precisão e Recall |
| Sobreamostragem (*Upsampling*) | Random Forest | 0,621 | Alto Recall, mas aumento de falsos positivos |
| Subamostragem (*Downsampling*) | Random Forest | 0,612 | Perda de informações relevantes da classe majoritária |

A estratégia de **ponderação de pesos (`class_weight='balanced'`)** demonstrou o melhor desempenho na validação, dispensando a duplicação artificial de registros e ajudando a reduzir o risco de *overfitting*.

### 6.3. Desempenho Final no Conjunto de Teste
Após o ajuste fino de hiperparâmetros (`n_estimators=300`, `max_depth=10`, `min_samples_leaf=2`), o modelo final foi avaliado no conjunto de teste cego (2.000 clientes):

* **$F_1$-Score Final:** **0,6269** (meta de 0,59 superada)
* **AUC-ROC:** **0,8598** (excelente capacidade de separação de classes)
* **Recall (Sensibilidade):** **67%** (272 de 407 clientes em risco de churn detectados)
* **Precisão:** **59%** (272 verdadeiros positivos vs. 191 falsos positivos)
* **Acurácia Global:** **82%**

> **Interpretação de Negócio:** O modelo identifica 2 em cada 3 clientes prestes a sair antes do cancelamento. Em termos financeiros, o custo de ofertar uma ação de retenção a 191 clientes que não sairiam (falsos positivos) é significativamente menor do que o prejuízo de perder os 272 clientes em risco real.

---

## 7. Visualizações

### Matriz de Confusão e Curva ROC
![Matriz de Confusão e Curva ROC](matriz_confusao_curva_roc.png)

---

## 8. Estrutura do Repositório

```text
├── datasets/
│   └── Churn.csv               # Base de dados bruta (10.000 registros)
├── tests/                      # Testes automatizados (pytest)
├── app.py                      # Aplicativo Streamlit (live demo)
├── notebook.ipynb              # Notebook com todo o pipeline analítico e de modelagem
├── matriz_confusao_curva_roc.png # Gráficos de avaliação do modelo final
├── requirements.txt            # Dependências do projeto
├── .gitignore
├── LICENSE
└── README.md                   # Documentação do projeto
```

---

## 9. How to run / Como Executar o Projeto

1. Clone o repositório:
   ```bash
   git clone https://github.com/derikpetiz/Analise_de_Evasao_Beta_Bank.git
   cd Analise_de_Evasao_Beta_Bank
   ```
2. Instale as dependências (Python 3.12 recomendado):
   ```bash
   pip install -r requirements.txt
   ```
3. Execute o aplicativo Streamlit:
   ```bash
   streamlit run app.py
   ```
4. Ou abra o notebook de análise:
   ```bash
   jupyter notebook notebook.ipynb
   ```
5. Rode os testes:
   ```bash
   pytest
   ```

---

### Reprodutibilidade (seed)

A seed é fixa em `42`: `SEED = 42` em `app.py` e `random_state=42` no notebook (divisão treino/teste e modelos), para que os resultados sejam reproduzíveis.

## 10. Limitations / Limitações

- O modelo foi treinado em um único banco de dados histórico (10.000 clientes); o desempenho em outros bancos, períodos ou carteiras pode ser diferente.
- O limiar de decisão foi otimizado para $F_1$ neste conjunto de dados; em produção, o custo de falsos positivos vs. falsos negativos deve ser definido com o negócio e pode pedir outro limiar.
- Não há monitoramento de drift nem retreino automático: sem isso, o desempenho tende a cair conforme o comportamento dos clientes muda.
- Os resultados vêm de uma única divisão treino/validação/teste (60/20/20); validação cruzada ou validação temporal daria uma estimativa mais robusta do desempenho.

---

## 11. Autor

**Derik Petiz** — Cientista de Dados & IA | Churn, Retenção e Monetização B2B

* 20+ anos de experiência em gestão de relacionamento B2B, aplicando Machine Learning para proteger receita.
* Currently pursuing an MBA in Data Science and AI (TripleTen), expected 2027.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Derik_Petiz-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/derikpetiz)
[![GitHub](https://img.shields.io/badge/GitHub-derikpetiz-black?style=flat&logo=github)](https://github.com/derikpetiz)
