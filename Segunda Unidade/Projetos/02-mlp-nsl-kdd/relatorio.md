# Problema 2 - Rede MLP para Detecção de Ataques em Redes de Computadores

Código completo e executado: [`src/problema2.ipynb`](src/problema2.ipynb)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade/blob/main/Segunda%20Unidade/Projetos/02-mlp-nsl-kdd/src/problema2.ipynb)

## 1. Problema e dados

Classificar conexões de rede como normais (0) ou ataques (1) com uma rede MLP em PyTorch. Dataset: NSL-KDD
(Canadian Institute for Cybersecurity, UNB), obtido pelo link do Kaggle do enunciado
([`data/`](data/)):

| Arquivo | Conexões | Normais | Ataques | Tipos de ataque |
|---|---|---|---|---|
| `KDDTrain+.txt` | 125.973 | 67.343 | 58.630 (46,5%) | 22 |
| `KDDTest+.txt` | 22.544 | 9.711 | 12.833 (56,9%) | 37 |

Um detalhe importante do NSL-KDD: **17 tipos de ataque do teste não aparecem no treino** (`apache2`, `httptunnel`,
`mailbomb`, `mscan`, `named`, `processtable`, `ps`, `saint`, `sendmail`, `snmpgetattack`, `snmpguess`,
`sqlattack`, `udpstorm`, `worm`, `xlock`, `xsnoop` e `xterm`). São 3.750 conexões, ou 29% dos ataques do teste. O
conjunto de teste foi montado assim de propósito, para medir a capacidade de detectar ataques novos.

## 2. Tarefa 1 - Preparação dos dados

- Leitura com `pandas` e os nomes de colunas do enunciado; a coluna `difficulty_level` foi descartada.
- Binarização do rótulo: `normal` → 0 e qualquer tipo de ataque → 1.
- Valores ausentes: nenhum. O atributo numérico `num_outbound_cmds` vale 0 em todo o treino e foi removido
  (38 → 37 atributos numéricos), pois não carrega informação e teria desvio padrão nulo no z-score.
- One-hot encoding de `protocol_type` (3 categorias), `service` (70) e `flag` (11): 37 + 84 = 121 atributos. O
  teste foi reindexado com as mesmas colunas do treino (todas as categorias do teste existem no treino).
- Validação: os últimos 20% do `KDDTrain+` (25.195 conexões, 46,6% de ataques), separados **sem embaralhamento**
  (`shuffle=False`); os 80% iniciais (100.778 conexões, 46,5% de ataques) formam o treino. Assim a validação fica
  fixa e igual para todas as topologias. Só a ordem dos mini-batches de treino é sorteada a cada época, pelo
  `DataLoader`.
- Padronização z-score dos 37 atributos numéricos, com média e desvio calculados **só nas 100.778 conexões de
  treino** e aplicados à validação e ao teste. As colunas do one-hot ficaram com 0 e 1.
- Tensores em `TensorDataset` e `DataLoader` com mini-batches de 256 (394 mini-batches por época).

## 3. Tarefa 2 - Implementação da MLP em PyTorch

- Classe `MLP` herdando de `nn.Module`. O construtor recebe o número de entradas, a lista de neurônios das camadas
  ocultas e a função de ativação, e monta um `nn.Sequential` com `nn.Linear` + ativação para cada camada oculta. O
  método `forward` aplica essa sequência.
- A camada de saída tem 1 neurônio **sem função de ativação**: a rede devolve o logit $z$, e a
  `BCEWithLogitsLoss` aplica a sigmoide internamente, $\ell = -[y\log\sigma(z) + (1-y)\log(1-\sigma(z))]$.
  Juntar a sigmoide e a entropia cruzada binária em uma única função é numericamente mais estável do que usar uma
  sigmoide na saída seguida da `BCELoss`. A sigmoide só é aplicada explicitamente na hora de prever.
- Otimizador Adam com taxa de aprendizagem 10⁻³; mini-batches de 256 vindos do `DataLoader`.

## 4. Tarefa 3 - Treinamento, monitoramento e escolha da topologia

A função `treinar` roda até 50 épocas. Em cada época, registra a loss média de treino (média sobre os mini-batches)
e a loss de validação (calculada no fim da época, com a rede em modo de avaliação), e guarda os pesos da época com a
menor loss de validação. No fim, esses pesos são restaurados. Ela também aceita uma paciência para a parada
antecipada. Todas as topologias começam com a mesma semente e veem os mini-batches na mesma ordem.

### Comparação de topologias

| Topologia (camadas ocultas) | Parâmetros | Melhor época | Menor loss de validação | Loss de validação na época 50 | Acurácia na validação |
|---|---|---|---|---|---|
| 64 (ReLU) | 7.873 | 42 | 0,01105 | 0,01234 | 0,9966 |
| 32-16 (ReLU) | 4.449 | 50 | 0,01163 | 0,01163 | 0,9972 |
| **128-64 (ReLU)** | 23.937 | 38 | **0,00829** | 0,01135 | 0,9974 |
| 256-128-64 (ReLU) | 72.449 | 40 | 0,00898 | 0,00947 | 0,9979 |
| 128-64 (Tanh) | 23.937 | 48 | 0,00884 | 0,00944 | 0,9974 |
| 128-64 (Sigmoide) | 23.937 | 50 | 0,01335 | 0,01335 | 0,9956 |

![Curvas de loss de cada topologia](resultados/curvas_topologias.png)

- Todas passam de 99,5% de acurácia na validação: dentro da distribuição do treino, o problema é fácil para uma MLP.
  A loss de validação é o critério mais sensível para diferenciar as topologias.
- As redes menores (64 e 32-16) ficaram com loss maior: falta capacidade.
- A rede mais profunda (256-128-64) tem três vezes mais parâmetros, mas não superou a 128-64 e teve a curva de
  validação mais instável (pico na época 25).
- Com as mesmas camadas, a ReLU foi melhor que a Tanh e bem melhor que a sigmoide. A sigmoide satura e tem derivada
  no máximo 0,25, o que enfraquece o gradiente propagado para trás e torna o aprendizado mais lento: depois de 50
  épocas, ela ainda estava descendo.

**Topologia escolhida: duas camadas ocultas com 128 e 64 neurônios e ReLU** (menor loss de validação: 0,00829).

### Parada antecipada

![Curva de loss do modelo escolhido](resultados/curva_loss.png)

O modelo escolhido foi treinado de novo com paciência de 10 épocas. A menor loss de validação ocorreu na época 38, e
o treinamento parou na época 48, depois de 10 épocas sem melhora; os pesos da época 38 foram restaurados. As curvas
mostram que a loss de treino continua caindo até o fim (0,0060 na época 38 e ainda menor depois), enquanto a de
validação para de cair a partir da época 30–38 e oscila entre 0,008 e 0,013. Esse é o início do sobreajuste: a rede
continua se ajustando ao treino sem ganhar nada na validação. A distância entre as curvas é pequena e a
validação não dispara, então o sobreajuste é leve, mas a parada antecipada é útil: interrompe épocas que não
trazem ganho e garante que o modelo final seja o da época de melhor generalização, e não o da última época.

## 5. Tarefa 4 - Avaliação final no conjunto de teste (KDDTest+)

Matriz de confusão com limiar de 0,5 sobre a saída da sigmoide (linhas = real, colunas = previsto):

|  | Previsto: normal | Previsto: ataque |
|---|---|---|
| Real: normal | 9.445 (VN) | 266 (FP) |
| Real: ataque | 4.211 (FN) | 8.622 (VP) |

![Matriz de confusão no teste](resultados/matriz_confusao.png)

Métricas com ataque (1) como classe positiva:

| Métrica | Validação | Teste (KDDTest+) |
|---|---|---|
| Acurácia | 0,9974 | 0,8014 |
| Precisão | 0,9977 | 0,9701 |
| Recall | 0,9968 | 0,6719 |
| F1-score | 0,9972 | 0,7939 |

No teste, a precisão continua alta (quando a rede acusa um ataque, acerta 97% das vezes), mas o recall cai para
67%: 4.211 dos 12.833 ataques passaram como conexões normais. A queda em relação à validação (99,7% de acurácia) não
é sobreajuste da rede, e sim **mudança de distribuição** entre o treino e o teste, que no NSL-KDD é intencional:

- **Ataques de tipos novos:** dos 3.750 ataques de tipos que não existem no treino, só 44% foram detectados (recall
  de 0,442).
- **Ataques raros no treino:** mesmo entre os tipos conhecidos, o recall foi de 0,767, porque o teste tem muitos
  ataques do tipo R2L (acesso remoto não autorizado), que quase não aparecem no treino: `guess_passwd` tem 53
  conexões no treino e 1.231 no teste (recall de 8%), e `warezmaster` tem 20 no treino e 944 no teste (recall de 21%).
- **Ataques bem representados no treino** (DoS e Probe) são quase todos detectados: `neptune` 100%, `smurf` 99,7%,
  `portsweep` 99,4% e `ipsweep` 98,6%.

| Tipo de ataque | Conexões no teste | Recall | Existe no treino? |
|---|---|---|---|
| neptune | 4.657 | 1,000 | sim |
| guess_passwd | 1.231 | 0,082 | sim (53 conexões) |
| mscan | 996 | 0,665 | não |
| warezmaster | 944 | 0,206 | sim (20 conexões) |
| apache2 | 737 | 0,859 | não |
| satan | 735 | 0,850 | sim |
| processtable | 685 | 0,012 | não |
| smurf | 665 | 0,997 | sim |
| snmpguess | 331 | 0,000 | não |
| saint | 319 | 0,975 | não |
| mailbomb | 293 | 0,000 | não |

Alguns ataques novos são detectados porque se parecem com ataques conhecidos (o `saint` é uma varredura parecida com
o `satan`); outros (`snmpguess`, `mailbomb`, `processtable`) são vistos como tráfego normal. A validação, tirada do
mesmo arquivo do treino, superestima o desempenho real: um IDS em produção encontra justamente ataques novos.

### Qual erro é mais crítico em produção e como isso afeta o limiar

Em um IDS em produção, o erro mais crítico é o **falso negativo** (ataque classificado como normal). Um ataque não
detectado passa sem nenhum alerta: o invasor pode continuar a varredura, derrubar o serviço, roubar dados ou
escalar privilégios sem que ninguém reaja, e o prejuízo pode ser grande e difícil de reverter. O falso positivo
(conexão normal classificada como ataque) também tem custo, porque gera alarmes falsos que tomam tempo da equipe
de segurança e, em excesso, causam a "fadiga de alertas" (os analistas passam a ignorar os avisos) ou, se o IDS
bloquear conexões automaticamente, interrompem usuários legítimos. Ainda assim, um alarme falso pode ser verificado
e descartado, enquanto um ataque perdido não deixa nada para verificar.

Essa escolha afeta diretamente o limiar de decisão. Com o limiar padrão de 0,5, a conexão só vira "ataque" quando
a rede está mais confiante nisso do que no contrário. Como o falso negativo custa mais, o limiar deve ser
**reduzido**: a rede passa a alertar com probabilidades menores, o recall sobe (menos ataques perdidos) e a
precisão cai (mais alarmes falsos). O ponto exato depende do custo relativo dos dois erros e da capacidade da
equipe de analisar alertas, e deve ser escolhido em dados de validação, nunca no teste.

Para ilustrar o efeito, a mesma rede foi avaliada no teste com outros limiares:

| Limiar | FN (ataques não detectados) | FP (alarmes falsos) | Precisão | Recall | Acurácia |
|---|---|---|---|---|---|
| 0,90 | 4.533 | 232 | 0,973 | 0,647 | 0,789 |
| 0,70 | 4.356 | 253 | 0,971 | 0,661 | 0,796 |
| **0,50** | **4.211** | **266** | **0,970** | **0,672** | **0,801** |
| 0,30 | 4.025 | 291 | 0,968 | 0,686 | 0,809 |
| 0,10 | 3.663 | 318 | 0,966 | 0,715 | 0,823 |
| 0,05 | 3.528 | 342 | 0,965 | 0,725 | 0,828 |
| 0,01 | 3.213 | 533 | 0,948 | 0,750 | 0,834 |

![Precisão e recall em função do limiar](resultados/limiar.png)

Baixar o limiar de 0,5 para 0,01 recupera 998 ataques (FN de 4.211 para 3.213) ao custo de 267 alarmes falsos a
mais (FP de 266 para 533). Mesmo assim, um quarto dos ataques continua passando: para eles, a rede dá
probabilidade praticamente zero de ataque, ou seja, está "confiante" de que são normais. O limiar regula a troca
entre os dois erros, mas não resolve ataques que o modelo nunca viu; para isso, seria preciso incluir exemplos
desses ataques no treino e retreinar a rede periodicamente, ou combinar a MLP com técnicas de detecção de anomalias.

## 6. Conclusão

A MLP com duas camadas ocultas (128 e 64 neurônios, ReLU), saída sem ativação e `BCEWithLogitsLoss` foi a melhor
das seis topologias testadas, com 99,7% de acurácia na validação. A parada antecipada (paciência de 10 épocas)
encerrou o treino na época 48 e restaurou os pesos da época 38, antes de a loss de validação estagnar. No
`KDDTest+`, a rede obteve 80,1% de acurácia, 97,0% de precisão, 67,2% de recall e F1-score de 0,794: quase não dá
alarmes falsos, mas deixa passar um terço dos ataques, principalmente os de tipos novos e os de acesso remoto (R2L),
que são raros no treino. Como o falso negativo é o erro mais grave em um IDS, o limiar deve ficar abaixo de 0,5, o
que aumenta o recall em troca de mais alarmes falsos, mas a solução de fundo para os ataques novos é retreinar o
modelo com dados mais representativos.
