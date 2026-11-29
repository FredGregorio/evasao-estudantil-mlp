# Comparação de Modelos — Qual modelo da disciplina prevê melhor a evasão?

**Pergunta:** entre todos os modelos estudados em Sistemas Inteligentes ([repositório da disciplina](https://github.com/pedrothiag/intelligent-systems)), qual é o melhor para prever se um estudante vai **evadir** ou **se formar**?

**Modelos avaliados (na ordem da ementa):** Regressão Linear, Regressão Logística, kNN, Árvore de Decisão, K-Means, Perceptron, Adaline, MLP e CNN.

**Scripts:** [`src/compare_models.py`](../src/compare_models.py) e [`src/cv_epochs.py`](../src/cv_epochs.py) · **Resultados brutos:** [`model_comparison_results.json`](model_comparison_results.json) e [`cv_epochs_results.json`](cv_epochs_results.json)

## Resultado em uma frase

**A MLP foi a 1ª colocada nos três critérios definidos antes de olhar o teste (validação, validação cruzada e teste).** A vantagem sobre os modelos lineares (Adaline, Regressão Logística e Regressão Linear) é pequena e **não é estatisticamente significativa**. Sobre Árvore de Decisão, kNN e K-Means, a vantagem é significativa.

![Comparação de todos os modelos](figures/06_comparacao_todos_modelos.png)

---

## 1. Tabela geral (tarefa principal: Evadido vs. Formado, 118 atributos)

Ordenada pelo ROC-AUC médio da validação cruzada (VC, 5 folds × 2). O critério principal é o **ROC-AUC**, que não depende do limiar de decisão.

| # | Modelo | Melhor configuração (validação) | Tamanho | Val. AUC | VC AUC (média ± dp) | VC F1 | Teste AUC [IC 95%] | Teste F1 | Teste Acurácia |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **MLP** | 1 camada oculta (64) | 7.681 parâmetros | **0,9752** | **0,9515 ± 0,0101** | 0,8717 | **0,9680** [0,9522; 0,9810] | 0,8804 | 91,38% |
| 2 | Adaline | η = 0,001 | 119 parâmetros | 0,9721 | 0,9507 ± 0,0095 | 0,8687 | 0,9649 [0,9485; 0,9786] | 0,8689 | 90,09% |
| 3 | Regressão Logística | C = 0,1 | 119 parâmetros | 0,9723 | 0,9507 ± 0,0102 | **0,8719** | 0,9615 [0,9433; 0,9772] | 0,8850 | 91,56% |
| 4 | Regressão Linear | Ridge, α = 10 | 119 parâmetros | 0,9714 | 0,9504 ± 0,0091 | 0,8677 | 0,9653 [0,9489; 0,9792] | 0,8727 | 89,72% |
| 5 | CNN 1D | canais (16, 32), kernel 5 | 62.209 parâmetros | 0,9706 | 0,9487 ± 0,0104 | 0,8683 | 0,9593 [0,9418; 0,9747] | 0,8928 | 92,11% |
| 6 | Árvore de Decisão | gini, profundidade 8, folha ≥ 30, balanceada | 73 nós | 0,9666 | 0,9357 ± 0,0118 | 0,8567 | 0,9338 [0,9062; 0,9573] | 0,8726 | 90,09% |
| 7 | Perceptron | η = 0,001, sem penalidade | 119 parâmetros | 0,9709 | 0,9279 ± **0,0241** | 0,8478 | 0,9636 [0,9470; 0,9790] | **0,8995** | **92,29%** |
| 8 | kNN | k = 51, voto ponderado pela distância | guarda os 2.541 alunos | 0,9520 | 0,9270 ± 0,0131 | 0,8303 | 0,9327 [0,9072; 0,9567] | 0,8443 | 87,89% |
| 9 | K-Means | k = 40 grupos | 40 centróides | 0,9124 | 0,8780 ± 0,0237 | 0,7699 | 0,8950 [0,8638; 0,9243] | 0,8058 | 85,32% |
| — | *Dummy* (sempre "Formado") | — | — | — | — | — | 0,5000 | 0,0000 | 60,92% |

**Como ler:**
- No **ROC-AUC**, a MLP é a 1ª na validação, na VC e no teste.
- **F1 e acurácia dependem do limiar** e, num único teste de 545 alunos, oscilam bastante. O Perceptron e a CNN lideram essas duas colunas no teste, mas caem na VC (F1 de 0,848 e 0,868). Na VC, Regressão Logística (0,8719) e MLP (0,8717) empatam no topo do F1.
- A VC dá AUC menores (≈ 0,95) que o teste (≈ 0,97) para **todos** os modelos: cada fold treina com menos alunos (≈ 2.030) e a divisão de teste fixa é um pouco mais "fácil". O que vale é a comparação entre modelos dentro do mesmo protocolo.

![Métricas no teste e detecção precoce](figures/07_metricas_e_deteccao_precoce_todos_modelos.png)

---

## 2. A diferença é real? (significância estatística)

| Comparação | ΔAUC na VC (MLP − outro) | Folds em que a MLP venceu | p (t corrigido) | ΔAUC no teste [IC 95%] | p (bootstrap) | Leitura |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| MLP × Adaline | +0,0008 | 6/10 | 0,67 | +0,0031 [−0,0074; +0,0133] | 0,55 | empate |
| MLP × Regressão Logística | +0,0008 | 6/10 | 0,76 | +0,0065 [−0,0035; +0,0173] | 0,24 | empate |
| MLP × Regressão Linear | +0,0011 | 6/10 | 0,55 | +0,0027 [−0,0073; +0,0129] | 0,57 | empate |
| MLP × CNN 1D | +0,0028 | 6/10 | 0,39 | +0,0086 [+0,0003; +0,0184] | 0,04 | MLP melhor no teste; empate na VC |
| MLP × Árvore de Decisão | +0,0158 | 10/10 | 0,0002 | +0,0342 [+0,0156; +0,0557] | < 0,001 | **MLP melhor** |
| MLP × Perceptron | +0,0236 | 10/10 | 0,07 | +0,0043 [−0,0073; +0,0178] | 0,47 | MLP vence todos os folds; Perceptron instável |
| MLP × kNN | +0,0245 | 10/10 | 0,0001 | +0,0353 [+0,0174; +0,0545] | < 0,001 | **MLP melhor** |
| MLP × K-Means | +0,0735 | 10/10 | < 0,0001 | +0,0729 [+0,0470; +0,1011] | < 0,001 | **MLP melhor** |

---

## 3. Detecção precoce (ROC-AUC no teste, cada modelo reajustado na validação em cada momento)

| Modelo | Na matrícula (dia 1) | Após o 1º semestre | Após o 2º semestre |
| :--- | :---: | :---: | :---: |
| MLP | 0,8400 | 0,9477 | **0,9680** |
| Adaline | 0,8423 | 0,9452 | 0,9649 |
| Regressão Logística | **0,8453** | 0,9480 | 0,9615 |
| Regressão Linear | 0,8446 | 0,9465 | 0,9653 |
| CNN 1D | 0,8343 | **0,9496** | 0,9593 |
| Árvore de Decisão | 0,8030 | 0,9298 | 0,9338 |
| Perceptron | 0,8134 | 0,9350 | 0,9636 |
| kNN | 0,7812 | 0,9073 | 0,9327 |
| K-Means | 0,6755 | 0,8447 | 0,8950 |

Nos momentos precoces, os 5 primeiros (MLP, Adaline, Regressão Logística, Regressão Linear e CNN) ficam a no máximo 0,011 de distância, bem dentro do IC 95% (cerca de ±0,03 na matrícula). Ou seja, **empatam**. Árvore, kNN e K-Means ficam para trás em todos os momentos.

---

## 4. O que cada modelo revela sobre o problema

- **Modelos lineares quase alcançam a MLP.** A relação entre os dados e a evasão é quase linear: quanto menos disciplinas o aluno aprova e mais atrasa a mensalidade, maior o risco. A MLP ganha pouco porque há pouca não linearidade para capturar.
- **Adaline ≈ Regressão Linear** (VC 0,9507 × 0,9504), como a teoria prevê: os dois minimizam o mesmo erro quadrático. O Adaline chega lá por gradiente descendente (regra delta), e a regressão linear pela solução fechada.
- **Perceptron é instável:** o desvio-padrão na VC (0,0241) é 2,4× o da MLP, e um fold caiu para 0,864. A regra do Perceptron só converge se as classes forem linearmente separáveis, e aqui não são. Os pesos ficam oscilando, e o modelo final depende de onde o treino parou. No teste fixo ele pareceu bom (0,9636) por sorte da divisão; a VC revela o problema.
- **Árvore de Decisão** corta o espaço em "caixas" (um limiar por pergunta). Ela captura interações, mas varia muito com os dados e perde ≈ 0,016 de AUC na VC.
- **kNN** sofre com as 118 dimensões (101 delas são 0/1 do one-hot): a distância fica pouco informativa. Ele precisou de k = 51 vizinhos para suavizar, guarda todos os alunos de treino e é o mais lento para prever.
- **K-Means não usa o rótulo.** Com k = 2, a silhueta é 0,26 (estrutura de grupos fraca) e a concordância com o rótulo real é baixa (ARI 0,35). Ele isola um grupo de 576 alunos com **91,8% de evasão**, em que 94,8% não aprovaram nenhuma disciplina no 2º semestre. Mas deixa os outros 1.965 alunos misturados (23,7% de evasão). Mesmo com 40 grupos, é o pior modelo (AUC 0,895).
- **CNN 1D: a convolução não tem o que explorar numa tabela.** A convolução procura padrões **locais** (pixels vizinhos de uma imagem). Numa tabela, a ordem das colunas é arbitrária. No teste abaixo, embaralhar as colunas não mudou o resultado da CNN além do ruído da semente (amplitude 0,0048 contra 0,0082). Ou seja, ela não encontrou nenhum padrão espacial e virou uma MLP mais cara: **8× mais parâmetros** (62.209 × 7.681) e ≈ 2,4× mais tempo por treino. Nos 10 treinos de cada, **a melhor CNN (0,9649) ficou abaixo da pior MLP (0,9665)**.

![CNN vs. MLP](figures/08_cnn_sensibilidade_ordem_colunas.png)

---

## 5. Conclusão: trabalhar com a MLP

1. **Melhor ROC-AUC nos três critérios:** validação 0,9752, validação cruzada 0,9515 e teste 0,9680, com a escolha feita sem tocar no teste.
2. **É a melhor rede neural, que é o tema do projeto:** o Perceptron é instável, o Adaline é um modelo linear e a CNN custa 8× mais parâmetros sem ganhar nada.
3. **Supera com significância estatística** a Árvore de Decisão, o kNN e o K-Means.
4. **Limitação que deve ser dita na apresentação:** a MLP empata estatisticamente com os modelos lineares. Por isso a Regressão Logística deve aparecer como *baseline*: a MLP ganha por pouco, mas é a 1ª em todos os critérios de AUC.

### Observações de método

- **Limiar:** esta comparação usa a mesma regra para todos os modelos (máximo F1 nos quantis 5%–95% dos escores da validação). Por isso o F1 e a acurácia da MLP aqui (0,8804 e 91,38%, limiar 0,82) diferem um pouco do relatório principal (0,8824 e 91,19%, limiar 0,70, em que a busca ficou restrita a 0,30–0,70). O ROC-AUC, que não depende do limiar, é idêntico nos dois (0,9680), assim como a validação (0,9752).
- **Recall:** o limiar que maximiza o F1 favorece a precisão (96,1%) e deixa passar 40 dos 213 evadidos do teste (recall 81,2%). Para um sistema de alerta, a instituição pode baixar o limiar e trocar alguns alarmes falsos por mais alunos detectados.
- **Detecção precoce:** a arquitetura da MLP foi reescolhida na validação em cada momento: (128 → 64 → 32) na matrícula e (64 → 32) após o 1º semestre. Por isso os números diferem um pouco da tabela de detecção precoce do relatório principal, que fixou (64). Diferenças dessa ordem (≈ 0,01) estão dentro do intervalo de confiança.

---

## 6. Validação cruzada de 5 folds: treinar por mais épocas ajuda?

**Como foi feito** ([`src/cv_epochs.py`](../src/cv_epochs.py)):
- A MLP escolhida (1 camada oculta de 64) roda nos 5 folds da 1ª repetição da validação cruzada, com 3 sementes por fold: 15 treinos. O teste continua intocado.
- Cada treino vai até 400 épocas e é avaliado em todas elas. Dessa trajetória saem todas as estratégias abaixo, sem treinar de novo.

| Estratégia | AUC no fold (média ± dp, 15 treinos) |
| :--- | :---: |
| **Parada antecipada atual** (máx. 120 épocas, paciência 18) | **0,9508 ± 0,0074** |
| Mais paciência (máx. 400 épocas, paciência 60) | 0,9504 ± 0,0079 |
| Sem parada antecipada: 60 épocas fixas | 0,9468 ± 0,0072 |
| Sem parada antecipada: 120 épocas fixas | 0,9426 ± 0,0091 |
| Sem parada antecipada: 200 épocas fixas | 0,9408 ± 0,0102 |
| Sem parada antecipada: 400 épocas fixas | 0,9390 ± 0,0111 |
| Teto teórico (melhor época escolhida olhando o próprio fold)\* | 0,9537 ± 0,0061 |

\* Não vale na prática, porque escolhe a época olhando os dados de avaliação. Serve só de referência.

![Validação cruzada e número de épocas](figures/09_validacao_cruzada_epocas.png)

- **Mais épocas pioram.** Sem parada antecipada, a rede decora os alunos de treino: em 400 épocas a perda no treino cai de ≈ 0,7 para ≈ 0,012, enquanto a perda na validação sobe de ≈ 0,3 para ≈ 0,9. É o *overfitting*. O AUC cai de 0,951 para 0,939, e a parada atual vence as 400 épocas fixas nos 15 treinos.
- **Mais paciência não ajuda.** Ela escolhe a mesma época em 13 dos 15 treinos e fica pior nos outros 2, em que achou uma época "melhor" na validação que era pior no fold.
- **O limite de 120 épocas nunca é atingido.** A melhor época fica em média na ≈ 30ª, e o treino para no máximo na 89ª. Por isso, aumentar só o limite de épocas não muda nada.
- **A parada atual fica a 0,003 do teto teórico.** Não há ganho real a buscar no número de épocas.
- **Na mesma VC de 5 folds**, Adaline (0,9510), Regressão Logística (0,9509) e Regressão Linear (0,9507) ficam no mesmo patamar da MLP: o empate da seção 2 se mantém.

---

### Reprodutibilidade

```bash
python -m src.compare_models               # comparação completa (~14 min em CPU de 6 núcleos)
python -m src.compare_models --plots-only  # só redesenha as figuras 06–08 a partir do JSON
python -m src.compare_models --quick       # teste rápido: 1 semente, 3 folds (~6 min)
python -m src.cv_epochs                    # seção 6: VC de 5 folds até 400 épocas (~6 min, progresso ao vivo no terminal)
```

---

## Protocolo (idêntico para todos os modelos)

1. **Mesma tarefa e mesmos dados** do pipeline principal: `Evadido (1)` vs. `Formado (0)`, 3.630 estudantes, divisão estratificada **70% treino (2.541) / 15% validação (544) / 15% teste (545)** com `SEED = 42`.
2. **Mesmo pré-processamento sem vazamento:** `StandardScaler` + `OneHotEncoder` ajustados só no treino (40 colunas → 118 atributos).
3. **Hiperparâmetros escolhidos pelo ROC-AUC na validação.** As redes neurais (MLP e CNN) usam a média de 3 sementes (`42`, `102`, `202`), como no pipeline principal. O teste não participa de nenhuma escolha.
4. **Limiar de decisão** de cada modelo ajustado na validação (máximo F1), pela mesma regra para todos, inclusive para os modelos cuja saída não é uma probabilidade.
5. **Teste hold-out (545 alunos) usado uma única vez**, no fim, com IC 95% do ROC-AUC por bootstrap.
6. **Robustez:** validação cruzada estratificada **5 folds × 2 repetições** em treino + validação, com os hiperparâmetros fixados. A comparação com o melhor modelo usa o **teste t pareado corrigido de Nadeau & Bengio (2003)**, próprio para validação cruzada, e um **bootstrap pareado** no teste.
7. **Detecção precoce:** o protocolo inteiro (seleção + teste) é repetido nos 3 momentos: na matrícula, após o 1º semestre e após o 2º semestre.

### Grade de hiperparâmetros testada na validação

| Modelo | Implementação (como nos notebooks da disciplina) | Hiperparâmetros testados |
| :--- | :--- | :--- |
| Regressão Linear | `LinearRegression` / `Ridge` (scikit-learn) | `alpha` ∈ {0 (MQO), 1, 10, 100} |
| Regressão Logística | `LogisticRegression` | `C` ∈ {0,01 … 10} × `class_weight` ∈ {nenhum, balanceado} (14 combinações) |
| kNN | `KNeighborsClassifier` (distância euclidiana) | `k` ∈ {3 … 101} × peso ∈ {uniforme, distância} (18) |
| Árvore de Decisão | `DecisionTreeClassifier` | critério {gini, entropia} × profundidade {3 … 10, livre} × folha mínima {1, 10, 30} × `class_weight` (84) |
| K-Means | `KMeans` (k-means++, `n_init = 10`) | `k` ∈ {2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 60} |
| Perceptron | `Perceptron` | `eta0` ∈ {0,001 … 1} × penalidade {nenhuma, L2} × `class_weight` (16) |
| Adaline | `SGDClassifier(loss="squared_error")` | `eta0` ∈ {0,0001; 0,0003; 0,001} × `class_weight` (6) |
| MLP | PyTorch (`nn.Linear` + ReLU + Dropout, AdamW, early stopping) | ocultas ∈ {(32), (64), (64→32), (128→64→32)} |
| CNN 1D | PyTorch (estilo LeNet-5: Conv1d → ReLU → MaxPool, 2×, + densa) | canais ∈ {(8,16), (16,32)} × kernel ∈ {3, 5} |

### Como cada modelo foi adaptado à classificação binária

- **Regressão Linear:** é um modelo de regressão. Foi usada como *modelo de probabilidade linear*: mínimos quadrados sobre `y ∈ {0, 1}`, e a saída contínua vira o escore de risco (pode sair de [0, 1], por isso não é uma probabilidade de verdade).
- **K-Means:** é **não supervisionado**. Os grupos são formados **sem olhar o rótulo**; depois, a taxa de evasão de cada grupo no treino vira o escore de risco do aluno que cai nele (*cluster-then-label*).
- **Perceptron e Adaline:** o escore é a saída linear do neurônio (`decision_function`), como nos notebooks da disciplina.
- **CNN:** a CNN da disciplina (LeNet-5) recebe imagens. Aqui, cada aluno é uma linha de 118 números, então a rede foi adaptada para **1 dimensão**: a linha é lida como um "sinal" de 1 canal.
