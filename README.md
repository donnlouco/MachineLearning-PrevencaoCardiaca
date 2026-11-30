# Previsão de doença cardíaca (Triagem Doméstica / Smartwatch)

Projeto Final de Machine Learning (TADS · IFMS Campus Três Lagoas). Construímos um modelo de **classificação binária** que estima se um paciente tem doença cardíaca a partir de dados simples que ele mesmo consegue informar em casa ou via smartwatch/oxímetro (`Age`, `Sex`, `ChestPainType`, `MaxHR` e `ExerciseAngina`), disponibilizando-o por uma **API (FastAPI)** consumida por uma **interface** (formulário).

> **Em uma frase:** dado o perfil básico do usuário (idade, sexo, sintomas de dor no peito e frequência cardíaca máxima medida em smartwatch/oxímetro), **prever** a ocorrência de doença cardíaca **para que** o usuário e a equipe médica possam priorizar exames preventivos sem depender de exames laboratoriais ou aparelhos clínicos prévios.

## Membros do grupo

| Nome |
| :--- |
| Ana Clara Miguel |
| Vinicius Henrique |

---

## 1. Finalidade do projeto

Exames especializados do coração têm custo e tempo de espera, então saber quem tem maior chance de doença ajuda a decidir quem deve fazê-los primeiro. A ideia é criar uma **ferramenta de apoio à triagem inicial**: a pessoa preenche um formulário curto e recebe uma estimativa do risco, que ajuda a decidir **quem deve ser encaminhado primeiro para exames preventivos**.

**Quem usaria:** qualquer pessoa que queira ter uma noção inicial de risco antes de procurar atendimento, ou profissionais de saúde em uma triagem rápida sem equipamentos laboratoriais.

**O que o projeto NÃO é:** não é diagnóstico e não substitui avaliação médica. Ele apenas ajuda a **priorizar**.

### Como o projeto funciona

```text
┌────────────┐   JSON    ┌───────────────────┐   probabilidade   ┌─────────────┐
│ Formulário │ ────────► │ API (FastAPI)     │ ────────────────► │  Resposta   │
│ (interface)│           │ valida os campos  │                   │ ao usuário  │
└────────────┘           │ e chama o modelo  │                   └─────────────┘
                         └───────────────────┘
                            models/pipeline.joblib
```

A interface **consulta o modelo pela API, via HTTP**. Ela nunca carrega o arquivo do modelo diretamente.

**O que entra** (Cenário 3 — somente o que o usuário consegue informar em casa / smartwatch):

| Campo | Tipo | Valores / Faixa |
| :--- | :--- | :--- |
| `Age` | inteiro | `18` a `100` anos |
| `Sex` | texto | `M` ou `F` |
| `ChestPainType` | texto | `TA`, `ATA`, `NAP` ou `ASY` |
| `MaxHR` | inteiro | `60` a `220` bpm (medido no smartwatch/oxímetro) |
| `ExerciseAngina` | texto | `Y` ou `N` |

**O que sai** (resposta da API):

```json
{
  "modelo": "logisticregression-v1",
  "probabilidade_doenca": 0.82,
  "classificacao": "risco elevado",
  "mensagem": "Recomenda-se priorizar exames preventivos. Esta ferramenta não substitui avaliação médica."
}
```

---

## 2. Problema de Machine Learning

| Item | Definição |
| :--- | :--- |
| Tipo | Classificação binária |
| Alvo | `HeartDisease` (`1` = tem doença cardíaca, `0` = não tem) |
| Classe positiva | `1` (doença) |
| Entradas | 5 colunas acessíveis em casa / smartwatch (`Age`, `Sex`, `ChestPainType`, `MaxHR`, `ExerciseAngina`) |
| Colunas descartadas | `RestingECG`, `Oldpeak`, `ST_Slope`, `RestingBP`, `Cholesterol` e `FastingBS` (exigem exame clínico, sangue ou aparelho de pressão) |
| Métrica principal | **Recall da doença**, sujeito a um **piso de especificidade ≥ 0,70** |
| Baselines | Dummy (`most_frequent`), regra de uma variável (árvore de 1 divisão) e regressão logística |
| Validação | Divisão 80/20 estratificada (`random_state=42`) + validação cruzada estratificada de 5 partições no treino |

### Por que o recall é a métrica principal

Para a triagem preventiva, **deixar passar um paciente doente (falso negativo) é pior do que chamar um saudável para um exame a mais (falso positivo)**. O grupo decidiu aceitar mais alarmes falsos para perder menos doentes.

Só o recall engana: como 55,3% dos pacientes têm doença, um "modelo" que responde *sempre doente* tem recall `1,00` sem aprender nada. Por isso a métrica vem acompanhada de um **piso de especificidade (≥ 0,70)**:

| Métrica | O que mede |
| :--- | :--- |
| **Recall** (sensibilidade) | De cada 100 doentes, quantos o modelo encontra |
| **Especificidade** | De cada 100 saudáveis, quantos o modelo libera (precisa ficar ≥ 0,70) |
| Precisão | De quem foi marcado como doente, quantos realmente são |
| F1 | Equilíbrio entre precisão e recall |
| ROC AUC | Qualidade do ranqueamento, independente do limiar |

A acurácia não é usada como critério principal porque trata os dois tipos de erro como se custassem o mesmo.

---

## 3. Dados e Tabela de Decisões (Entrega 2 — EDA)

- **Dataset:** Heart Failure Prediction Dataset (Kaggle — *fedesoriano*).
- **Link da fonte:** https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
- **Tamanho:** 918 linhas × 12 colunas, sem duplicatas.
- **Balanceamento:** 508 pacientes com doença (55,3%) e 410 sem (44,7%).
- **Perfil:** 725 homens (78,9%) e 193 mulheres (21,1%).

### Tabela de decisões (o que foi feito com cada coluna e por quê)

Divisão estratificada 80/20 (`random_state=42`): **734 linhas de treino** e **184 linhas de teste** (mantido trancado durante toda a EDA e ajuste).

| Coluna | Tipo | Achado na EDA (treino) | Decisão | Onde |
| :--- | :--- | :--- | :--- | :--- |
| `Age` | numérica | Sem ausentes; simétrica (mediana 55 anos); relação moderada com alvo ($r = 0,25$) | Imputar mediana + `StandardScaler` | pipeline |
| `Sex` | categórica (binária) | 78,9% `M` (62,5% doença) vs. 21,1% `F` (28,4% doença); sem ausentes | Imputar moda + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` | pipeline |
| `ChestPainType` | categórica (nominal) | 4 categorias; `ASY` concentra 78,7% de doença vs. 14,0% em `ATA`; sem ausentes | Imputar moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `MaxHR` | numérica | Sem ausentes; forte relação inversa com doença (mediana 125 vs. 150 bpm, $r = -0,41$) | Imputar mediana + `StandardScaler` | pipeline |
| `ExerciseAngina` | categórica (binária) | 40,9% `Y` (84,7% doença) vs. 59,1% `N` (35,0% doença); sem ausentes | Imputar moda + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` | pipeline |
| `RestingECG` | categórica | Requer eletrocardiograma clínico (fora do escopo doméstico / smartwatch) | Remover | `limpar(df)` |
| `Oldpeak` | numérica | Requer teste ergométrico clínico (fora do escopo doméstico / smartwatch) | Remover | `limpar(df)` |
| `ST_Slope` | categórica | Requer eletrocardiograma de esforço (fora do escopo doméstico / smartwatch) | Remover | `limpar(df)` |
| `RestingBP` | numérica | Requer aparelho de pressão calibrado em repouso (fora do escopo doméstico) | Remover | `limpar(df)` |
| `Cholesterol` | numérica | Requer exame de sangue laboratorial (fora do escopo doméstico) | Remover | `limpar(df)` |
| `FastingBS` | binária | Requer exame de glicemia em jejum (fora do escopo doméstico) | Remover | `limpar(df)` |
| `HeartDisease` | alvo (binário) | 55,3% classe `1` e 44,7% classe `0` | Separar como `y` (`stratify=y`) | antes do split |

- **Sem vazamento:** a função `limpar(df)` (`src/limpeza.py`) executa apenas remoção determinística de colunas fora do escopo antes do *split*. Mediana, escala e *one-hot encoding* ficam dentro do `ColumnTransformer` no `Pipeline`, sendo aprendidos exclusivamente no treino.

---

## 4. Baselines (Entrega 1)

Baselines medidos por validação cruzada de 5 partições, **somente no treino** (média ± desvio padrão), com piso de especificidade ≥ 0,70:

| Baseline | Recall | Especificidade | Precisão | F1 | ROC AUC | Atende o piso? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Dummy (sempre "doença") | 1,00 ± 0,00 | 0,00 ± 0,00 | 0,55 ± 0,00 | 0,71 ± 0,00 | 0,50 ± 0,00 | não |
| 2. Regra de uma variável | 0,78 ± 0,03 | 0,74 ± 0,07 | 0,79 ± 0,05 | 0,78 ± 0,03 | 0,76 ± 0,04 | sim |
| 3. Regressão logística | **0,83 ± 0,05** | 0,75 ± 0,05 | 0,81 ± 0,04 | 0,82 ± 0,04 | 0,87 ± 0,03 | sim |

---

## 5. Modelo Avaliado (Entrega 3)

### Comparação em validação cruzada (5-fold estratificado no treino)

Todos os candidatos foram avaliados com o mesmo `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` e o mesmo pré-processador:

| Modelo | Recall (Treino) | Recall (Validação) | Desvio (±) | Especificidade (Val) | ROC AUC (Val) | Leitura |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (`DummyClassifier`)** | 1,000 | 1,000 | ± 0,000 | 0,000 | 0,500 | Régua mínima (reprova no piso de especificidade) |
| **Regressão Logística (padrão)** | 0,837 | 0,833 | ± 0,045 | 0,753 | 0,871 | Melhor equilíbrio e generalização sem overfitting |
| **SVM (`RBF`, `balanced`)** | 0,837 | 0,823 | ± 0,040 | 0,771 | 0,866 | Empate estatístico com a Regressão Logística |
| **Rede Neural (`MLPClassifier`)** | 0,852 | 0,820 | ± 0,042 | 0,756 | 0,865 | Boa capacidade não linear, mas menos explicável |
| **Regressão Logística (`balanced`)** | 0,813 | 0,808 | ± 0,041 | 0,777 | 0,871 | Alta especificidade, simples e interpretável |
| **k-NN (`k=11`)** | 0,835 | 0,803 | ± 0,044 | 0,759 | 0,858 | Sensível à escala e menor estabilidade |
| **Árvore de Decisão (`max_depth=6`)** | 0,904 | 0,768 | ± 0,048 | 0,741 | 0,806 | Overfitting (treino bem acima da validação) |

### Escolha, ajuste e resultado no teste (aberto uma única vez)

- **Modelo escolhido e ajustado (`GridSearchCV` somente no treino):** **SVM (`SVC` com kernel RBF, `C=1.0`, `gamma=0.05`, `class_weight=None`)** — escolhido por maximizar o **Recall** na validação cruzada (`0,865`) respeitando o piso de especificidade (`0,704 >= 0,70`), mantendo excelente capacidade de generalização.
- **Resultado no conjunto de teste ($n = 184$, aberto uma única vez):**
  - **Recall (métrica principal):** `0,824` (CV treino: `0,865`)
  - **Especificidade:** `0,768` (CV treino: `0,704` | Piso mínimo: `0,70`)
  - **Precisão:** `0,816`
  - **F1-Score:** `0,820` (CV treino: `0,822`)
  - **ROC AUC:** `0,875` (CV treino: `0,864`)

### Análise de erros e teste do "bom demais"

- **Custo dos erros:** Falsos Negativos (`FN`) são os mais graves, pois liberam um paciente com doença cardíaca sem encaminhamento preventivo; Falsos Positivos (`FP`) geram apenas uma recomendação cautelar de avaliação médica.
- **Onde o modelo erra:** Maior concentração de erros em pacientes assintomáticos (`ChestPainType = ASY`) com frequência cardíaca limítrofe e entre mulheres (`Sex = F`), sub-representadas na base (~21% do dataset).
- **Teste do "bom demais":** A importância por permutação distribui-se entre `ChestPainType`, `ExerciseAngina`, `MaxHR` e `Age` (nenhuma coluna carrega 100% da decisão sozinha), e uma árvore rasa (`max_depth=3`) obtém desempenho inferior ao pipeline final, descartando vazamento de dados.

---

## 6. Estrutura do repositório

```text
projeto-ml/
├── README.md                       ← documentação completa, tabela de decisões e métricas
├── requirements.txt                ← dependências com versão fixada do scikit-learn
├── data/
│   └── heart.csv                   ← dataset original
├── notebooks/
│   ├── 00_primeiro_contato.ipynb   ← Entrega 1: problema, split, métrica e baselines
│   ├── 01_eda.ipynb                ← Entrega 2: 5 perguntas da EDA, pré-processador e sanidade
│   └── 02_modelo.ipynb             ← Entrega 3: comparação, GridSearchCV, teste e análise de erros
├── models/
│   ├── pipeline.joblib             ← pré-processador + modelo final treinado
│   └── modelo.json                 ← metadados, métricas de CV/teste e esquema de entrada
├── src/
│   └── limpeza.py                  ← função determinística limpar(df) usada no treino e na API
├── api/                            ← Entrega 4: FastAPI
└── app/                            ← Entrega 4: interface do formulário
```

---

## 7. Como rodar

**Executar os notebooks localmente**

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Garanta que o CSV do dataset esteja em `data/heart.csv`.
3. Rode os notebooks na ordem:
   ```bash
   jupyter notebook notebooks/01_eda.ipynb
   jupyter notebook notebooks/02_modelo.ipynb
   ```

**No Google Colab**

1. Envie o `.ipynb` em *Arquivo → Fazer upload de notebook*.
2. Clique em *Ambiente de execução → Reiniciar sessão e executar tudo* e selecione `heart.csv` quando solicitado.

---

## 8. Boas práticas adotadas

| Prática | Como aplicamos | Situação |
| :--- | :--- | :--- |
| Reprodutibilidade | `random_state=42` em todo o projeto e versão do `scikit-learn` fixada no `requirements.txt` | feito |
| Baseline | Dummy, regra de uma variável e regressão logística comparados antes de modelos complexos | feito |
| Métrica definida antes | Recall da doença com piso de especificidade ≥ 0,70, justificada na seção 2 | feito |
| Teste trancado | Divisão estratificada logo após carregar; teste aberto uma única vez na Entrega 3 | feito |
| Análise de erros | Matriz de confusão, erro por sexo/sintoma e teste do "bom demais" (permutação + árvore rasa) | feito |
| Artefato pronto para API | `models/pipeline.joblib` (pré-processador + modelo) e `models/modelo.json` salvos e testados | feito |
| API e Interface | FastAPI com `pydantic` e formulário web consumindo via HTTP | Entrega 4 |

---

## 9. Uso responsável e limites

- **Não é diagnóstico.** A ferramenta apoia a priorização de exames preventivos e não substitui avaliação médica.
- **Base pequena e internacional.** São 918 pacientes, e o dataset não é brasileiro; os resultados **não** devem ser tratados como válidos para a população do Brasil.
- **Desequilíbrio entre sexos.** Cerca de 79% dos pacientes são homens, o que gera maior taxa de erro para mulheres (reportada na análise de erros da Entrega 3).
- **Para quem não usar.** Não aplicar em menores de 18 anos e não utilizar como triagem única em pacientes com sintomas cardíacos agudos.
- **Privacidade.** O dataset é público e anonimizado. Na aplicação, os dados digitados pelo usuário não são armazenados.

---

## 10. Referências

- Heart Failure Prediction Dataset (Kaggle): https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
- scikit-learn: https://scikit-learn.org
- FastAPI: https://fastapi.tiangolo.com
- Streamlit: https://streamlit.io
