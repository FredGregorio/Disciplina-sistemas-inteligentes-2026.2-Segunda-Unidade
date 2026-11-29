# Problema 1 - Rede Adaline para Classificação de Retornos de Radares Ionosféricos

Código completo e executado: [`src/problema1.ipynb`](src/problema1.ipynb)
[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade/blob/main/Segunda%20Unidade/Projetos/01-adaline-ionosphere/src/problema1.ipynb)

## 1. Problema e dados

Classificar os retornos do radar de Goose Bay (Labrador, Canadá) em **good** (+1: há estrutura eletrônica
coerente na ionosfera) ou **bad** (−1: o sinal atravessa a ionosfera), usando uma rede Adaline. Dataset: UCI
Ionosphere, com 351 amostras e 34 atributos contínuos ([`data/ionosphere.data`](data/ionosphere.data)): 225 good e
126 bad.

## 2. Tarefa 1 - Preparação dos dados

- Recodificação do rótulo: `g` → +1 e `b` → −1 (rótulos bipolares, que são a saída desejada $d$ do Adaline).
- Valores ausentes: nenhum.
- Atributo constante: `a2` vale 0 nas 351 amostras e foi removido (34 → 33 atributos). Ele não carrega nenhuma
  informação e, no z-score, geraria uma divisão por desvio padrão nulo.
- Observação: `a1` é o único atributo binário, e as 38 amostras com `a1 = 0` são todas bad.
- Divisão: 80% treino (280 amostras: 179 good e 101 bad) e 20% teste (71 amostras: 46 good e 25 bad),
  estratificada e com `random_state=42`.
- Padronização z-score: `StandardScaler` ajustado só no treino (cada atributo fica com média 0 e desvio 1) e
  depois aplicado ao teste, para não vazar informação do teste.

### Por que a normalização é necessária para a regra Delta ser estável

O Adaline minimiza o erro quadrático médio da saída linear $u = \mathbf{w}^T\mathbf{x}$ (com a entrada $x_0 = -1$
associada ao limiar). Chamando de $\mathbf{R} = E[\mathbf{x}\mathbf{x}^T]$ a matriz de autocorrelação das entradas
e de $\mathbf{p} = E[d\mathbf{x}]$:

$$E(\mathbf{w}) = \tfrac{1}{2}E\left[(d - \mathbf{w}^T\mathbf{x})^2\right] = \tfrac{1}{2}E[d^2] - \mathbf{p}^T\mathbf{w} + \tfrac{1}{2}\mathbf{w}^T\mathbf{R}\mathbf{w}
\qquad \nabla E = \mathbf{R}\mathbf{w} - \mathbf{p} \qquad \mathbf{w}^{\ast} = \mathbf{R}^{-1}\mathbf{p}$$

A regra Delta é a descida do gradiente nessa superfície quadrática. Na forma em lote,
$\mathbf{w}(t+1) = \mathbf{w}(t) - \eta(\mathbf{R}\mathbf{w}(t) - \mathbf{p})$. Subtraindo $\mathbf{w}^{\ast}$ dos dois
lados, o erro dos pesos $\mathbf{v} = \mathbf{w} - \mathbf{w}^{\ast}$ evolui como

$$\mathbf{v}(t+1) = (\mathbf{I} - \eta\mathbf{R})\mathbf{v}(t).$$

Como $\mathbf{R}$ é simétrica, $\mathbf{R} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^T$, e cada componente de
$\mathbf{v}$ na base dos autovetores evolui de forma independente:

$$v'_i(t) = (1 - \eta\lambda_i)^tv'_i(0) \quad\Longrightarrow\quad \text{estável} \iff |1 - \eta\lambda_i| \lt 1 \quad \forall i \iff 0 \lt \eta \lt \frac{2}{\lambda_{max}}.$$

Além disso, a direção mais lenta converge com constante de tempo $\tau \approx 1/(\eta\lambda_{min})$; como $\eta$ é
limitado por $2/\lambda_{max}$, o tempo de convergência cresce com o número de condicionamento
$\kappa = \lambda_{max}/\lambda_{min}$.

A escala dos dados entra diretamente em $\mathbf{R}$: $R_{jj} = E[x_j^2] = \sigma_j^2 + \mu_j^2$ e
$\lambda_{max} \geq \max_j R_{jj}$. Um atributo com valores grandes (por exemplo, na casa dos milhares) torna
$\lambda_{max}$ enorme e obriga a usar um $\eta$ minúsculo; com esse $\eta$, as direções de atributos pequenos
(autovalores pequenos) praticamente não se movem. Com um único $\eta$, o processo ou diverge nas direções de escala
grande ou se arrasta nas de escala pequena. Depois do z-score, $\mu_j = 0$ e $\sigma_j = 1$ para todo atributo,
então $R_{jj} = 1$, $\text{tr}(\mathbf{R}) = n + 1$ e $\lambda_{max} \leq n + 1$ independentemente das unidades
originais; a média nula ainda desacopla o limiar ($x_0 = -1$) dos demais pesos. A faixa estável de $\eta$ passa a
ser conhecida de antemão e a superfície de erro fica mais "redonda" (menor $\kappa$).

O treinamento aqui é amostra a amostra (regra Delta online). Após a atualização com a amostra $k$, o erro nessa
mesma amostra vira $e_k^{+} = (1 - \eta\lVert\mathbf{x}_k\rVert^2)e_k$, então cada atualização só é estável se
$0 \lt \eta \lt 2/\lVert\mathbf{x}_k\rVert^2$. Com z-score, $E[\lVert\mathbf{x}\rVert^2] = n + 1 = 34$ (33 atributos
mais o $x_0$), o que dá $\eta \lt 2/34 \approx 0{,}059$ em média.

Valores calculados no conjunto de treino:

| | λmin | λmax | κ = λmax/λmin | 2/λmax (lote) | 2/E[‖x‖²] (online) | 2/max‖x‖² |
|---|---|---|---|---|---|---|
| Sem normalização | 0,0168 | 6,671 | 398 | 0,300 | 0,140 | 0,059 |
| Com z-score | 0,0635 | 8,922 | 141 | 0,224 | 0,059 | 0,015 |

Neste dataset os atributos já estão entre −1 e 1 (são valores de autocorrelação normalizados), então o z-score
não reduziu $\lambda_{max}$: ele até aumentou um pouco, porque os desvios passaram de 0,32–0,66 para 1. O ganho
foi no condicionamento: $\kappa$ caiu de 398 para 141 (2,8 vezes menor), graças à centralização e à equalização
das variâncias. Em conjuntos com atributos em unidades diferentes, o efeito sobre $\lambda_{max}$ é o que decide
entre convergir e divergir. Os limites da tabela também explicam o resultado da Tarefa 2 (próxima seção).

## 3. Tarefa 2 - Adaline e estudo da taxa de aprendizagem

Implementação em NumPy (classe `Adaline`), seguindo a convenção do notebook da disciplina:

- entrada de limiar $x_0 = -1$ (o peso $w_0$ é o limiar);
- pesos iniciais pequenos, sorteados de uma distribuição normal com média 0 e desvio 0,1;
- atualização amostra a amostra pela regra Delta, $\mathbf{w} \leftarrow \mathbf{w} + \eta(d - u)\mathbf{x}$,
  com as amostras embaralhadas a cada época;
- função de perda: EQM no conjunto de treino ao fim de cada época (a época 0 é a perda com os pesos iniciais);
- N = 200 épocas para todas as taxas. A mesma semente faz todos os treinos começarem com os mesmos pesos e verem
  as amostras na mesma ordem: só o η muda.

Como conferência, o `SGDClassifier(loss="squared_error", penalty=None, learning_rate="constant")` do
scikit-learn (que é um Adaline) chegou exatamente à mesma matriz de confusão no teste (Tarefa 3).

| η | Épocas | EQM final | Menor EQM (época) | Desvio do EQM nas 50 últimas épocas | Situação |
|---|---|---|---|---|---|
| 10⁻⁴ | 200 | 0,3849 | 0,3849 (200) | 0,0019 | convergiu, ainda caindo |
| **10⁻³** | 200 | **0,3702** | **0,3700 (168)** | **0,0005** | **convergiu** |
| 10⁻² | 200 | 0,4030 | 0,3829 (190) | 0,0378 | convergiu, com oscilações |
| 5 × 10⁻² | 2 | 1,1 × 10⁹ | - | - | divergiu |
| 10⁻¹ | 1 | 9,4 × 10²⁷ | - | - | divergiu |

![Curvas de convergência para cada η](resultados/convergencia_eta.png)

- η = 10⁻⁴: curva perfeitamente suave, mas lenta; depois de 200 épocas o EQM ainda está caindo (0,385). O desvio
  nas últimas épocas, nesse caso, vem da tendência de queda e não de oscilação.
- η = 10⁻³: chega perto do mínimo em cerca de 50 épocas e fica estável; as oscilações são mínimas (desvio de
  0,0005) e o EQM final é o menor de todos (0,370).
- η = 10⁻²: cai rápido nas primeiras épocas, mas oscila bastante em torno do mínimo (EQM entre 0,38 e 0,61). Na
  regra online, cada amostra empurra os pesos com força proporcional a η, e o EQM fica acima do mínimo por um
  "desajuste" que cresce com η.
- η = 5 × 10⁻² e η = 10⁻¹: divergem logo nas primeiras épocas, de acordo com a análise da Tarefa 1: 0,1 está
  acima de 2/E[‖x‖²] ≈ 0,059, e 0,05 está abaixo da média, mas bem acima do limite das amostras de maior norma
  (2/max‖x‖² ≈ 0,015). Basta uma dessas amostras amplificar o erro para a instabilidade se propagar.

**Escolha: η = 10⁻³**, que tem a convergência suave e o menor valor da função de perda.

## 4. Tarefa 3 - Avaliação no conjunto de teste (η = 10⁻³)

Matriz de confusão (linhas = real, colunas = previsto):

|  | Previsto: bad | Previsto: good |
|---|---|---|
| Real: bad | 19 | 6 |
| Real: good | 0 | 46 |

![Matriz de confusão](resultados/matriz_confusao.png)

Métricas com good (+1) como classe positiva:

| Métrica | Valor |
|---|---|
| Acurácia | 0,915 |
| Precisão | 0,885 |
| Recall | 1,000 |
| F1-score | 0,939 |

Por classe:

| Classe | Precisão | Recall | F1-score | Amostras |
|---|---|---|---|---|
| bad (−1) | 1,000 | 0,760 | 0,864 | 25 |
| good (+1) | 0,885 | 1,000 | 0,939 | 46 |
| Média macro | 0,942 | 0,880 | 0,901 | 71 |

O Adaline acerta 91,5% do teste e não erra nenhum retorno good, mas classifica 6 dos 25 retornos bad como good
(recall de bad = 0,76). Isso é coerente com a natureza dos dados: os retornos good têm estrutura e se agrupam,
enquanto os bad são parecidos com ruído e se espalham pelo espaço de atributos, de modo que uma fronteira linear
não consegue separá-los todos (a própria descrição do dataset no UCI registra que os modelos acertam muito mais os
good do que os bad). A classe good também é maioria no treino (64%), o que puxa a fronteira para o lado
dela. Como o teste tem só 71 amostras, cada amostra vale cerca de 1,4 ponto percentual de acurácia.

## 5. Tarefa 4 - Qual erro é mais crítico

O erro mais crítico é **classificar um retorno bad como good** (falso positivo, considerando good como classe
positiva; ou falso negativo, se a classe de interesse for a ausência de estrutura). A classe bad é justamente o
sinal de alerta: ausência de estrutura, que pode indicar falha de transmissão ou interferência. Se o sistema
automático a rotula como good, a falha passa em silêncio: o operador confia em uma ionosfera que não está refletindo
o sinal, e enlaces de rádio HF, correções de posicionamento e alertas de tempestade geomagnética podem ser tomados
com base em uma informação errada. O erro contrário (good classificado como bad) gera um alarme falso: custa uma
verificação ou uma nova sondagem, mas não esconde o problema.

Justamente esse é o único tipo de erro do modelo (6 de 6 erros). Para reduzi-lo, dá para subir o limiar de decisão
aplicado à saída linear $u$ (exigir $u \geq$ limiar, em vez de $u \geq 0$, para declarar good):

| Limiar | bad → good | good → bad | Recall de bad | Recall de good | Acurácia |
|---|---|---|---|---|---|
| 0,00 | 6 | 0 | 0,76 | 1,000 | 0,915 |
| 0,25 | 3 | 4 | 0,88 | 0,913 | 0,901 |
| 0,50 | 1 | 11 | 0,96 | 0,761 | 0,831 |
| 0,75 | 0 | 27 | 1,00 | 0,413 | 0,620 |

Com limiar 0,25, os erros críticos caem pela metade (6 → 3) com uma perda pequena de acurácia; limiares maiores
eliminam os erros críticos, mas disparam alarmes falsos demais. A tabela é ilustrativa: em operação, o limiar
deveria ser escolhido em um conjunto de validação, de acordo com o custo de cada tipo de erro. Outra opção seria
dar peso maior à classe bad no treinamento.

## 6. Conclusão

A padronização z-score, junto com a remoção do atributo constante `a2`, deixou a superfície de erro mais bem
condicionada e tornou previsível a faixa estável da taxa de aprendizagem: as taxas acima do limite teórico
(η ≥ 0,05) divergiram, η = 10⁻² oscilou e η = 10⁻⁴ ficou lento. Com η = 10⁻³, o Adaline convergiu de forma suave
para o menor EQM (0,370) e obteve 91,5% de acurácia e F1-score de 0,939 no teste, com o mesmo resultado do
`SGDClassifier` do scikit-learn. Todos os erros foram retornos bad classificados como good, que é o erro mais
perigoso para o monitoramento automático; subir o limiar de decisão reduz esses erros em troca de alarmes falsos.
Por ser um modelo linear, o Adaline tem um teto de desempenho neste problema, e um modelo não linear (como uma
MLP) poderia separar melhor os retornos bad.
