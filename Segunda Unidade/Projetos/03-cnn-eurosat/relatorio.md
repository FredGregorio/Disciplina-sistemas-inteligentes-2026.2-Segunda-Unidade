# Problema 3 - Rede CNN para Classificação de Uso e Cobertura do Solo em Imagens de Satélite

Código completo e executado: [`src/problema3.ipynb`](src/problema3.ipynb)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade/blob/main/Segunda%20Unidade/Projetos/03-cnn-eurosat/src/problema3.ipynb)

## 1. Problema e dados

Classificar imagens do satélite Sentinel-2 em 10 classes de uso e cobertura do solo com uma rede neural
convolucional em PyTorch. Dataset: EuroSAT, versão RGB (Helber et al., 2019), com 27.000 imagens de 64 × 64 pixels
e 10 m por pixel, carregado com `torchvision.datasets.EuroSAT` (o notebook baixa o arquivo na primeira execução;
ver [`data/Readme.txt`](data/Readme.txt)).

## 2. Tarefa 1 - Preparação dos dados

| Classe | Imagens | Classe | Imagens |
|---|---|---|---|
| AnnualCrop | 3.000 | Pasture | 2.000 |
| Forest | 3.000 | PermanentCrop | 2.500 |
| HerbaceousVegetation | 3.000 | Residential | 3.000 |
| Highway | 2.500 | River | 2.500 |
| Industrial | 2.500 | SeaLake | 3.000 |

![Imagens por classe](resultados/distribuicao_classes.png)

O conjunto é **levemente desbalanceado**: as classes têm de 2.000 (Pasture, 7,4% do total) a 3.000 imagens
(11,1%), uma razão de 1,5 entre a maior e a menor, contra 10% por classe se fosse balanceado. É um desbalanceamento
pequeno: nenhuma classe é rara, todas têm milhares de exemplos, e não foi preciso usar pesos por classe ou
reamostragem. Mesmo assim, por causa dele, a avaliação olha também para as métricas por classe e para a média macro
(que dá o mesmo peso a todas as classes), e não só para a acurácia.

![Cinco imagens de cada classe](resultados/amostras_por_classe.png)

- Divisão estratificada com `random_state=42`: 70% treino (18.900), 15% validação (4.050) e 15% teste (4.050),
  com a mesma proporção de cada classe nos três conjuntos (duas chamadas de `train_test_split`: 70/30 e depois os
  30% divididos ao meio).
- Conversão para tensores com `transforms.ToTensor()`: os valores de 0 a 255 viram valores em [0, 1], no formato
  canal × altura × largura (3 × 64 × 64).
- Normalização z-score por canal com média e desvio calculados **só nas imagens de treino**:
  média (R, G, B) = (0,344; 0,380; 0,408) e desvio (R, G, B) = (0,202; 0,137; 0,115), aplicados com
  `transforms.Normalize` aos três conjuntos.
- `DataLoader`s com mini-batches de 64; só o de treino embaralha (`shuffle=True`).

## 3. Tarefa 2 - Topologia da CNN

Classe `CNN` (herda de `nn.Module`), exatamente com a topologia pedida:

| Camada | Configuração | Saída |
|---|---|---|
| Entrada | imagem RGB | 3 × 64 × 64 |
| Conv 1 + ReLU | 32 filtros 3 × 3, stride 1, padding 1 | 32 × 64 × 64 |
| Max pooling | janela 2 × 2, stride 2 | 32 × 32 × 32 |
| Conv 2 + ReLU | 64 filtros 3 × 3, stride 1, padding 1 | 64 × 32 × 32 |
| Max pooling | janela 2 × 2, stride 2 | 64 × 16 × 16 |
| Conv 3 + ReLU | 128 filtros 3 × 3, stride 1, padding 1 | 128 × 16 × 16 |
| Max pooling | janela 2 × 2, stride 2 | 128 × 8 × 8 |
| Flatten | - | 8.192 |
| Densa + ReLU | 128 neurônios | 128 |
| Saída | 10 neurônios, sem ativação (logits) | 10 |

- Com kernel 3 × 3 e stride 1, o padding de 1 pixel de zeros preserva a largura e a altura:
  $(64 + 2 \cdot 1 - 3)/1 + 1 = 64$. Cada pooling 2 × 2 com stride 2 divide as dimensões por 2 (64 → 32 → 16 → 8).
- Total de 1.143.242 parâmetros treináveis, dos quais 1.048.704 (92%) estão na primeira camada densa
  (8.192 × 128 + 128). As três convoluções somam só 93.248, graças à conectividade local e ao compartilhamento de
  pesos.
- Otimizador Adam (taxa de aprendizagem 10⁻³) e entropia cruzada (`nn.CrossEntropyLoss`). A saída não tem
  softmax porque essa função de perda já aplica a log-softmax internamente sobre os logits.

## 4. Tarefa 3 - Treinamento e monitoramento (sem data augmentation)

A função `treinar` roda 30 épocas. Em cada época, registra a loss e a acurácia de treino (médias sobre os
mini-batches da época) e de validação (calculadas no fim da época, com a rede em modo de avaliação), e guarda os
pesos da época com a **menor loss de validação**, que são restaurados no fim (parada antecipada por *checkpoint*).

![Curvas sem data augmentation](resultados/curvas_sem_aug.png)

| Indicador | Valor |
|---|---|
| Época selecionada (menor loss de validação) | 6 |
| Loss de treino / validação na época 6 | 0,230 / 0,339 |
| Acurácia de treino / validação na época 6 | 0,919 / 0,885 |
| Loss de validação na época 30 | 0,578 (71% acima do mínimo) |
| Acurácia de treino / validação na época 30 | 0,992 / 0,893 |

Há **sobreajuste claro**. Depois da época 6, a loss de treino continua caindo (de 0,23 para 0,03) e a acurácia de
treino chega a 99%, enquanto a loss de validação sobe (até 0,87 na época 28) e a acurácia de validação fica
estagnada em torno de 88% a 90%, com quedas pontuais (83% na época 13). A rede passa a decorar o conjunto de treino: tem 1,14 milhão de parâmetros (92% deles na camada
densa) para 18.900 imagens. A loss de validação sobe mais do que a acurácia cai porque a rede fica confiante demais
nos próprios erros: a entropia cruzada pune muito uma probabilidade alta dada à classe errada. A parada antecipada é
necessária; os pesos usados no teste são os da época 6.

## 5. Tarefa 4 - Avaliação no conjunto de teste (sem data augmentation)

![Matriz de confusão sem data augmentation](resultados/matriz_confusao_sem_aug.png)

**Acurácia global: 0,8941** (3.621 de 4.050 imagens). Métricas por classe:

| Classe | Precisão | Recall | F1-score |
|---|---|---|---|
| AnnualCrop | 0,8613 | 0,9244 | 0,8917 |
| Forest | 0,9780 | 0,8889 | 0,9313 |
| HerbaceousVegetation | 0,8690 | 0,8400 | 0,8542 |
| Highway | 0,8776 | 0,8027 | 0,8384 |
| Industrial | 0,9175 | 0,9493 | 0,9332 |
| Pasture | 0,7857 | 0,9533 | 0,8614 |
| PermanentCrop | 0,8135 | 0,8373 | 0,8252 |
| Residential | 0,9624 | 0,9667 | 0,9645 |
| River | 0,8610 | 0,8427 | 0,8518 |
| SeaLake | 0,9905 | 0,9311 | 0,9599 |
| **Média macro** | **0,8916** | **0,8936** | **0,8912** |

As melhores classes são as de textura ou cor muito característica (Residential, SeaLake, Industrial). As piores são
PermanentCrop, Highway, River e HerbaceousVegetation. Pasture tem recall alto e precisão baixa: muitas imagens de
outras classes (principalmente Forest) são classificadas como pasto.

### Pares de classes mais confundidos

| Par | A → B | B → A | Total de erros |
|---|---|---|---|
| HerbaceousVegetation × PermanentCrop | 31 | 26 | 57 |
| Highway × River | 18 | 24 | 42 |
| Forest × Pasture | 38 | 0 | 38 |

![Exemplos de erros nos três pares mais confundidos](resultados/erros_pares.png)

- **HerbaceousVegetation × PermanentCrop:** as duas classes são áreas de vegetação com textura irregular e as mesmas
  cores (verde, bege e marrom, que mudam com a estação do ano). O que define uma cultura permanente (fileiras de
  árvores frutíferas, vinhedos, olivais) são detalhes de poucos metros, que somem na resolução de 10 m por pixel. Nos
  exemplos, a vegetação herbácea seca e com trilhas parece uma plantação, e talhões de cultura permanente com solo
  exposto parecem vegetação natural.
- **Highway × River:** as duas são estruturas lineares e estreitas que atravessam a imagem, com poucas dezenas de
  metros de largura, ou seja, só alguns pixels nessa resolução. O asfalto e a água são escuros e aparecem cercados
  pelo mesmo tipo de paisagem; além disso, rodovias costumam acompanhar rios, e várias imagens têm os dois. Os filtros
  aprendem "faixa contínua atravessando a cena", e a diferença de cor e de traçado nem sempre basta.
- **Forest × Pasture:** as duas são superfícies verdes e uniformes, quase sem estrutura. Na versão RGB não existe a
  banda do infravermelho próximo, que é a que melhor separa a vegetação densa (floresta) da rasteira (pasto); restam
  só a tonalidade e a textura fina. Florestas com clareiras, trilhas ou copas mais claras ficam parecidas com pastos.
  O erro aparece só nesse sentido (floresta prevista como pasto).

## 6. Tarefa 5 - Data augmentation

Transformações aplicadas **só às imagens de treino**, sorteadas de novo cada vez que uma imagem é lida (ou seja,
a cada época):

```python
transform_aug = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomChoice([transforms.RandomRotation((angulo, angulo)) for angulo in (0, 90, 180, 270)]),
    normalizar,
])
```

As rotações aleatórias são de 0°, 90°, 180° ou 270°. Em uma imagem quadrada, elas apenas reposicionam os pixels (não
há interpolação nem cantos vazios preenchidos com preto) e, combinadas com os espelhamentos horizontal e vertical,
produzem com a mesma probabilidade as 8 orientações possíveis do quadrado. A validação e o teste continuam só com a
normalização.

![Exemplos de imagens aumentadas](resultados/exemplos_augmentation.png)

A rede foi treinada de novo com a mesma topologia, a mesma inicialização (mesma semente), os mesmos hiperparâmetros
(Adam com taxa de 10⁻³, mini-batches de 64, 30 épocas) e o mesmo critério de parada antecipada. Para que o
resultado seja reprodutível, além das sementes do PyTorch e do NumPy foi fixada a do módulo `random` do Python, que é
o que o `RandomChoice` do torchvision usa para sortear a rotação.

![Curvas com data augmentation](resultados/curvas_com_aug.png)

![Matriz de confusão com data augmentation](resultados/matriz_confusao_com_aug.png)

**Acurácia global: 0,9430.** Métricas por classe, comparadas com o modelo sem augmentation:

| Classe | Precisão | Recall | F1-score | F1-score sem augmentation |
|---|---|---|---|---|
| AnnualCrop | 0,8843 | 0,9511 | 0,9165 | 0,8917 |
| Forest | 0,9734 | 0,9756 | 0,9745 | 0,9313 |
| HerbaceousVegetation | 0,9543 | 0,8822 | 0,9169 | 0,8542 |
| Highway | 0,9652 | 0,8880 | 0,9250 | 0,8384 |
| Industrial | 0,9580 | 0,9733 | 0,9656 | 0,9332 |
| Pasture | 0,9019 | 0,9500 | 0,9253 | 0,8614 |
| PermanentCrop | 0,9169 | 0,9120 | 0,9144 | 0,8252 |
| Residential | 0,9611 | 0,9889 | 0,9748 | 0,9645 |
| River | 0,9194 | 0,9120 | 0,9157 | 0,8518 |
| SeaLake | 0,9866 | 0,9844 | 0,9855 | 0,9599 |
| **Média macro** | **0,9421** | **0,9418** | **0,9414** | **0,8912** |

### Comparação dos dois modelos

| | Sem augmentation | Com augmentation |
|---|---|---|
| Época selecionada pela parada antecipada | 6 | 23 |
| Menor loss de validação | 0,339 | 0,170 |
| Acurácia de validação na época selecionada | 0,885 | 0,946 |
| Loss de validação na época 30 | 0,578 (+71% sobre o mínimo) | 0,170 (+0,4% sobre o mínimo) |
| Distância treino-validação na época 30 (loss) | 0,553 | 0,082 |
| Distância treino-validação na época 30 (acurácia) | 9,9 pontos | 2,8 pontos |
| Acurácia no teste | 0,894 | 0,943 |
| F1-score macro no teste | 0,891 | 0,941 |
| Erros HerbaceousVegetation × PermanentCrop | 57 | 30 |
| Erros Highway × River | 42 | 21 |
| Erros Forest × Pasture | 38 | 8 |

![Comparação das curvas](resultados/comparacao_curvas.png)

- **Distância entre as curvas:** com augmentation, as curvas de treino e de validação ficam muito mais próximas. Na
  época 30, a diferença de acurácia caiu de 9,9 para 2,8 pontos percentuais e a de loss, de 0,55 para 0,08. A loss
  de validação não dispara mais: ela cai até a época 23 e depois oscila entre 0,17 e 0,28, terminando a época 30
  praticamente no mínimo (0,170). As métricas de treino com augmentation são menores do que sem augmentation porque
  são medidas em imagens transformadas, mais difíceis de decorar: o treino ficou mais difícil e a validação ficou
  melhor, que é o efeito esperado de um regularizador.
- **Época selecionada:** passou da época 6 para a época 23. Sem augmentation, a rede começa a decorar o treino muito
  cedo; com augmentation, ela continua aprendendo características úteis por muito mais tempo, e nas últimas épocas a
  validação apenas oscila em torno do mínimo, sem sinal de sobreajuste. A parada antecipada continua útil para
  escolher a melhor época, mas deixa de ser indispensável.
- **Teste:** a acurácia subiu de 89,4% para 94,3% e o F1-score macro de 0,891 para 0,941, com melhora no F1 de
  **todas** as 10 classes, principalmente PermanentCrop (+0,089), Highway (+0,087), Pasture e River (+0,064 cada) e
  HerbaceousVegetation (+0,063).
- **Pares mais confundidos:** os erros caíram 47% em HerbaceousVegetation × PermanentCrop (57 → 30), 50% em
  Highway × River (42 → 21) e 79% em Forest × Pasture (38 → 8). Rodovias e rios aparecem em qualquer direção, e as
  rotações ensinam a rede a reconhecê-los pela forma e pela cor, e não pela orientação. Mesmo assim, esses dois pares
  continuam sendo os mais confundidos pelo novo modelo, porque a ambiguidade entre eles está na própria imagem RGB de
  10 m. O terceiro par passa a ser AnnualCrop × Pasture (18 erros).
- **Variação entre execuções:** em duas execuções preliminares, antes de fixar a semente do módulo `random`, a
  acurácia no teste com augmentation foi de 94,5% e 95,0%. Só o sorteio das transformações muda o resultado em
  menos de 1 ponto percentual, bem menos do que o ganho de cerca de 5 pontos trazido pelo data augmentation.

### Por que essas transformações são adequadas para imagens de satélite

As imagens do EuroSAT são tiradas de cima (visada vertical, ou nadir), então não existe um "lado de cima" natural:
uma floresta, uma plantação ou uma área residencial continuam sendo a mesma classe se a imagem for espelhada ou
girada, e o mesmo rio ou a mesma rodovia podem aparecer em qualquer direção. Por isso, espelhamentos e rotações
geram exemplos novos e **realistas**, sem mudar o rótulo, e ensinam a rede a não depender da orientação. Isso é
diferente de fotos comuns, em que girar 180° uma cena (céu embaixo) cria uma imagem que não existe no mundo real.

### Por que não aplicar augmentation na validação e no teste

- A validação e o teste servem para estimar o desempenho em imagens reais, do jeito que elas chegam ao sistema.
  As transformações são uma técnica de regularização do treino, e não parte do problema.
- As transformações são aleatórias: aplicadas à validação ou ao teste, cada avaliação veria imagens diferentes e
  as métricas mudariam a cada execução, o que atrapalharia a comparação entre modelos e a escolha da época na
  parada antecipada.
- A validação precisa ser idêntica nos dois experimentos (com e sem augmentation) para que a comparação seja justa.

## 7. Conclusão

A CNN pedida (três blocos convolução + ReLU + max pooling com 32, 64 e 128 filtros, uma camada densa de 128
neurônios e 10 saídas) sobreajusta rapidamente o EuroSAT RGB quando treinada sem regularização: a menor loss de
validação ocorre na época 6, e a parada antecipada é indispensável para obter 89,4% de acurácia e F1-score macro de
0,891 no teste. Os erros se concentram em classes visualmente parecidas na resolução de 10 m (vegetação herbácea ×
cultura permanente, rodovia × rio e floresta × pasto). Com espelhamentos e rotações de 90° aplicados só ao treino, a
mesma rede deixou de decorar as imagens, continuou melhorando até a época 23 e chegou a 94,3% de acurácia e F1-score
macro de 0,941, melhorando todas as classes e reduzindo de 47% a 79% os erros nos três pares mais confundidos.
