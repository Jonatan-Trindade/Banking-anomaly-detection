<div align="center">

![Banner do projeto](banner.jpg)

</div>


<div align="center">

# Detecção de Anomalias em Transações Financeiras

**Isolation Forest · Python · scikit-learn**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-IsolationForest-F7931E?logo=scikitlearn&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-visualização-4C72B0)
![Status](https://img.shields.io/badge/status-concluído-2EA043)
![License](https://img.shields.io/badge/license-MIT-blue)

*Um detector de anomalias não supervisionado, com limiar calibrado e classificação em três faixas: **Normal**, **Suspeito** e **Anomalia**.*

</div>

---

## Sobre o projeto

Este projeto identifica transações atípicas a partir de duas variáveis (`transacao1` e `transacao2`) usando o algoritmo **Isolation Forest**, uma abordagem não supervisionada que não depende de rótulos prévios.

O modelo é treinado em um conjunto histórico e aplicado a novas transações, atribuindo a cada uma um **score de anomalia**. A partir desse score, cada transação é classificada em uma de três faixas, o que reduz falsos positivos sem descartar os casos de fronteira.

## Destaques

- **Treino no histórico e inferência em novos dados**, com a mesma regra de classificação nos dois fluxos.
- **Score via `decision_function()`**, centrado em `0`: valores menores indicam transações mais anômalas.
- **Limiar calibrado em `-0.04`**, escolhido para filtrar casos limítrofes que o corte padrão marcava como anomalia sem serem tão atípicos.
- **Faixa intermediária "Suspeito"**, que preserva os casos de fronteira para revisão em vez de misturá-los aos normais.
- **Validação com análise de erros**, incluindo a inspeção dos casos que o modelo não classificou como anomalia.

## Modelo e configuração

| Parâmetro | Valor |
|---|---|
| Algoritmo | `IsolationForest` (scikit-learn) |
| `n_estimators` | 150 |
| `max_samples` | 256 |
| `contamination` | `"auto"` |
| `random_state` | 42 |
| Score utilizado | `decision_function()` |

### Por que `decision_function()` e não `score_samples()`?

O `decision_function()` desconta o `offset_` do modelo e centraliza os scores em torno de `0`, o que torna o limiar interpretável. O `score_samples()` retorna valores brutos negativos, de modo que um corte como `-0.04` acabava marcando praticamente tudo como anomalia.

## Classificação em três faixas

O corte padrão em `0` marcava como anomalia casos limítrofes, muito próximos do comportamento normal. Para reduzir esses falsos positivos sem perder informação, a classificação foi dividida em três faixas:

| Faixa | Condição | Interpretação |
|---|---|---|
| **Anomalia** | `score <= -0.04` | Claramente fora do padrão; gera alerta |
| **Suspeito** | `-0.04 < score < 0` | Caso de fronteira; candidato a revisão manual |
| **Normal** | `score >= 0` | Dentro do padrão |

> O limiar de `-0.04` é uma **decisão de projeto**, e não o resultado de uma fórmula estatística. Foi definido a partir da análise dos resultados e do volume de alertas desejado (cerca de 5%).

```python
import numpy as np

LIMIAR_ANOMALIA = -0.04
LIMIAR_NORMAL = 0.0
COLUNAS = ["transacao1", "transacao2"]

def classificar(dados, modelo):
    dados = dados.copy()
    dados["score_anomalia"] = modelo.decision_function(dados[COLUNAS])
    dados["status_anomalia"] = np.select(
        [
            dados["score_anomalia"] <= LIMIAR_ANOMALIA,
            dados["score_anomalia"] < LIMIAR_NORMAL,
        ],
        ["Anomalia", "Suspeito"],
        default="Normal",
    )
    dados["flag_anomalia"] = (dados["status_anomalia"] == "Anomalia").astype(int)
    return dados
```

## Resultados

### Aplicação em novos dados

O modelo foi aplicado a **2.525 transações** novas:

| Resultado | Quantidade | Proporção |
|---|---|---|
| Anomalias (`score <= -0.04`) | 131 | 5,19% |
| Demais (Suspeito + Normal) | 2.394 | 94,81% |

O pior score encontrado foi **-0.261459** (índice `2523`). Os casos mais extremos se concentram entre os índices `2500` e `2524`, além de alguns outliers pontuais, como os índices `1102` e `1073`.

### Visualização

<div align="center">

<img src="Detec%C3%A7%C3%A3o%20de%20Anomalias%20bancaria/output6.png" alt="Dispersão dos novos dados" width="85%">

*Pontos cinza: histórico. Azul: anomalias. Verde: suspeitos. O X vermelho marca o índice 2501.*

</div>

### Análise dos registros mais extremos (índices 2500 a 2524)

Como não há rótulos reais, a validação foi feita inspecionando os 25 registros mais extremos do arquivo de teste:

| Classificação | Registros |
|---|---|
| Anomalia | 22 |
| Suspeito | 2 |
| Normal | 1 |

Considerando como alerta tudo que não é "Normal", o modelo sinalizou **24 dos 25 registros**. Os casos que ficaram de fora da faixa "Anomalia" merecem atenção:

| Índice | Score | Classificação | Leitura |
|---|---|---|---|
| 2508 | -0.0374 | Suspeito | A apenas 0.0026 do limiar; praticamente uma anomalia |
| 2511 | -0.0145 | Suspeito | Caso de fronteira, na borda de um grupo denso |
| 2501 | +0.0276 | Normal | Localizado na borda de um agrupamento denso do histórico |

## Limitações

- **Ausência de rótulos reais.** Sem um gabarito, não é possível calcular matriz de confusão, precisão ou recall de forma rigorosa. A validação se apoia na proporção de alertas e na inspeção dos casos extremos.
- **Anomalias dentro de regiões densas.** O Isolation Forest tem mais dificuldade em detectar pontos atípicos que ficam na borda de agrupamentos densos, como ocorreu com o índice `2501`.
- **Limiar fixo.** O corte em `-0.04` é uma escolha de projeto e deve ser revisitado se a distribuição dos dados mudar.

## Próximos passos

- [ ] Testar a **estabilidade** do modelo com diferentes sementes (`random_state`).
- [ ] Comparar com outros métodos, como **Local Outlier Factor** e **One-Class SVM**.
- [ ] Realizar um **teste sintético**, inserindo anomalias conhecidas para medir recall e ROC AUC.
- [ ] Comparar com uma abordagem estatística simples (z-score robusto).

## Tecnologias

`Python` · `pandas` · `NumPy` · `scikit-learn` · `Seaborn` · `Matplotlib` · `joblib`

## Como executar

```bash
# 1. Clonar o repositório
git clone https://github.com/Jonatan-Trindade/deteccao-anomalias-isolation-forest.git
cd deteccao-anomalias-isolation-forest

# 2. (Opcional) Criar um ambiente virtual
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Instalar as dependências
pip install -r requirements.txt

# 4. Abrir o notebook
jupyter notebook
```

## Autor

**Jonatan Trindade**
Cientista de Dados · Belém, PA

[![LinkedIn](https://img.shields.io/badge/LinkedIn-jonatan--trindade-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/jonatan-trindade/)
[![GitHub](https://img.shields.io/badge/GitHub-Jonatan--Trindade-181717?logo=github&logoColor=white)](https://github.com/Jonatan-Trindade)

---

<div align="center">

Se este projeto foi útil, considere deixar uma ⭐ no repositório.

</div>
