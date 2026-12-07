# Previsão de doença cardíaca (Triagem Doméstica)

Projeto Final de Machine Learning (TADS · IFMS Campus Três Lagoas). Construímos um modelo de **classificação binária** que estima se um paciente tem doença cardíaca a partir de dados simples que ele mesmo consegue informar (`Age`, `Sex`, `ChestPainType` e `ExerciseAngina`), disponibilizando-o por uma **API (FastAPI)** consumida por uma **interface** (formulário em Streamlit).

> **Em uma frase:** dado o perfil básico e os sintomas percebidos do usuário (idade, sexo, tipo de dor/desconforto no peito e angina ao esforço), **prever** a ocorrência de doença cardíaca **para que** o usuário e a equipe médica possam priorizar exames preventivos sem depender de exames laboratoriais, aparelhos clínicos ou teste ergométrico máximo prévios.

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

A interface **consulta o modelo pela API, via HTTP** (`:8000` pela API e `:8501` pela interface). Ela nunca carrega o arquivo do modelo diretamente.

**O que entra** (somente o que o usuário consegue informar sem exames clínicos ou `MaxHR` de esforço):

| Campo | Tipo | Valores / Faixa |
| :--- | :--- | :--- |
| `Age` | inteiro | `18` a `100` anos |
| `Sex` | texto | `M` ou `F` |
| `ChestPainType` | texto | `TA`, `ATA`, `NAP` ou `ASY` |
| `ExerciseAngina` | texto | `Y` ou `N` |

**O que sai** (resposta da API em `POST /predict`):

```json
{
  "previsao": "1",
  "rotulo": "com doença cardíaca",
  "confianca": 0.743,
  "modelo": "svc-v2",
  "aviso": "Ferramenta de apoio educacional/preventivo baseada em dados históricos; não constitui diagnóstico médico nem substitui avaliação cardiológica profissional. Em caso de dor no peito, falta de ar ou mal-estar súbito, procure atendimento médico/SAMU (192)."
}
```

---

## 2. Problema de Machine Learning

| Item | Definição |
| :--- | :--- |
| Tipo | Classificação binária |
| Alvo | `HeartDisease` (`1` = tem doença cardíaca, `0` = não tem) |
| Classe positiva | `1` (doença) |
| Entradas | 4 colunas (`Age`, `Sex`, `ChestPainType`, `ExerciseAngina`) |
| Colunas descartadas | `RestingECG`, `Oldpeak`, `ST_Slope`, `RestingBP`, `Cholesterol`, `FastingBS` e `MaxHR` (exigem exame clínico, sangue, aparelho de pressão ou teste ergométrico máximo) |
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
| `Age` | numérica | Sem ausentes; simétrica (mediana 55 anos); relação moderada com alvo | Imputar mediana + `StandardScaler` | pipeline |
| `Sex` | categórica (binária) | 78,9% `M` vs. 21,1% `F`; sem ausentes | Imputar moda + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` | pipeline |
| `ChestPainType` | categórica (nominal) | 4 categorias (`TA`, `ATA`, `NAP`, `ASY`); `ASY` concentra alta proporção de casos positivos na base clínica | Imputar moda + `OneHotEncoder(handle_unknown="ignore")` | pipeline |
| `ExerciseAngina` | categórica (binária) | `Y` ou `N`; sem ausentes | Imputar moda + `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` | pipeline |
| `MaxHR` | numérica | Requer teste ergométrico máximo (não corresponde à frequência em repouso no sofá) | Remover | `limpar(df)` |
| `RestingECG` | categórica | Requer eletrocardiograma clínico (fora do escopo doméstico) | Remover | `limpar(df)` |
| `Oldpeak` | numérica | Requer teste ergométrico clínico (fora do escopo doméstico) | Remover | `limpar(df)` |
| `ST_Slope` | categórica | Requer eletrocardiograma de esforço (fora do escopo doméstico) | Remover | `limpar(df)` |
| `RestingBP` | numérica | Requer aparelho de pressão calibrado em repouso (fora do escopo doméstico) | Remover | `limpar(df)` |
| `Cholesterol` | numérica | Requer exame de sangue laboratorial (fora do escopo doméstico) | Remover | `limpar(df)` |
| `FastingBS` | binária | Requer exame de glicemia em jejum (fora do escopo doméstico) | Remover | `limpar(df)` |
| `HeartDisease` | alvo (binário) | 55,3% classe `1` e 44,7% classe `0` | Separar como `y` (`stratify=y`) | antes do split |

- **Sem vazamento:** a função `limpar(df)` (`src/limpeza.py`) executa apenas remoção determinística de colunas fora do escopo antes do *split* e na entrada da API. Mediana, escala e *one-hot encoding* ficam dentro do `ColumnTransformer` no `Pipeline`, sendo aprendidos exclusivamente no treino.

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

### Comparação e ajuste em validação cruzada (5-fold estratificado no treino)

Todos os candidatos foram avaliados com o mesmo `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` e o mesmo pré-processador, com ajuste de hiperparâmetros via `GridSearchCV` restrito ao treino priorizando **Recall** com **Especificidade ≥ 0,70**.

- **Artefato atual:** `models/pipeline.joblib` e `models/modelo.json` (`svc-v2`, sem `MaxHR`), avaliados no conjunto de teste ($n = 184$, aberto uma única vez) e validados por testes automatizados em `tests/test_api.py`.

### Análise de erros e teste do "bom demais"

- **Custo dos erros:** Falsos Negativos (`FN`) são os mais graves, pois liberam um paciente com doença cardíaca sem encaminhamento preventivo; Falsos Positivos (`FP`) geram apenas uma recomendação cautelar de avaliação médica.
- **Onde o modelo erra:** Maior concentração de erros em pacientes assintomáticos (`ChestPainType = ASY`, que na base clínica de investigação inclui casos de isquemia silenciosa e concentra alta proporção de positivos em relação a `ATA`/`NAP`) e entre mulheres (`Sex = F`), sub-representadas na base (~21% do dataset).
- **Teste do "bom demais":** A importância por permutação distribui-se entre as variáveis de entrada (nenhuma coluna carrega 100% da decisão sozinha), e uma árvore rasa (`max_depth=3`) obtém desempenho inferior ao pipeline final, descartando vazamento de dados.

---

## 6. Estrutura do repositório

```text
MachineLearning-PrevencaoCardiaca/
├── README.md                       ← documentação completa, tabela de decisões e métricas
├── requirements.txt                ← dependências com versão fixada do scikit-learn
├── data/
│   └── heart.csv                   ← dataset original
├── notebooks/
│   ├── 01_eda.ipynb                ← análise exploratória e decisões da Entrega 2
│   ├── 01_segundo_contato_limpo.ipynb
│   └── 02_modelo.ipynb             ← comparação, GridSearchCV, teste e exportação de artefatos
├── models/
│   ├── pipeline.joblib             ← pré-processador + modelo final treinado
│   └── modelo.json                 ← metadados, métricas de CV/teste e esquema de entrada
├── src/
│   └── limpeza.py                  ← função determinística limpar(df) usada no treino e na API
├── api/
│   └── main.py                     ← Entrega 4: API FastAPI (/health, /modelo, /predict)
├── app/
│   └── app.py                      ← Entrega 4: interface do formulário em Streamlit
└── tests/
    └── test_api.py                 ← Entrega 4: testes automatizados com pytest
```

---

## 7. Como rodar

**Rodar a aplicação em 3 comandos (com ambiente virtual `.venv` ativado)**

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Suba a API FastAPI (porta `8000`):
   ```bash
   uvicorn api.main:app --reload
   ```
3. Em outro terminal (com o `.venv` ativo), suba a interface Streamlit (porta `8501`):
   ```bash
   streamlit run app/app.py
   ```

Para rodar os testes automatizados da API:
```bash
python -m pytest tests -q
```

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
| API, Testes e Interface | FastAPI com `pydantic`, `tests/test_api.py` passando e formulário Streamlit tratando `422` e API fora do ar | feito |

---

## 9. Uso responsável e limites

- **Não é diagnóstico.** A ferramenta é de apoio educacional/preventivo, não substitui avaliação médica e não deve ser usada como decisão final. Em caso de dor no peito, falta de ar ou mal-estar súbito, procure atendimento médico ou o SAMU (`192`).
- **Base pequena e internacional.** São 918 pacientes, e o dataset não é brasileiro; os resultados **não** devem ser tratados como válidos para a população do Brasil.
- **Desequilíbrio entre sexos e viés da base clínica.** Cerca de 79% dos pacientes são homens e os dados vêm de contexto de investigação clínica (onde `ASY` pode refletir ausência de dor relatada em avaliação clínica / isquemia silenciosa), gerando maior taxa de erro para mulheres e limites claros de interpretação.
- **Para quem não usar.** Não aplicar em menores de 18 anos e não utilizar como triagem única em pacientes com sintomas cardíacos agudos.
- **Privacidade.** O dataset é público e anonimizado. Na aplicação, os dados digitados pelo usuário não são armazenados.

---

## 10. Referências

- Heart Failure Prediction Dataset (Kaggle): https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction
- scikit-learn: https://scikit-learn.org
- FastAPI: https://fastapi.tiangolo.com
- Streamlit: https://streamlit.io