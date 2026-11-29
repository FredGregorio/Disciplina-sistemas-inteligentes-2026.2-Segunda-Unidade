# Sistemas Inteligentes - 2026.2 (Unidade 2)

Repositório com os projetos da segunda unidade da disciplina **PAM0466 - Sistemas Inteligentes** (UFERSA - Centro
Multidisciplinar de Pau dos Ferros), semestre **2026.2**.

**Discente:** Frederico Gregório Emidio Santos Ferreira\
**Docente:** Pedro Thiago Valério de Souza

Os projetos da primeira unidade estão no repositório
[Disciplina-sistemas-inteligentes-2026.2](https://github.com/FredGregorio/Disciplina-sistemas-inteligentes-2026.2).

## Projetos - Unidade 2

Cada projeto tem um notebook com o código executado e um relatório (`relatorio.md`) com as análises pedidas.

| # | Problema | Técnica | Dataset | Notebook | Relatório | Colab |
|---|---|---|---|---|---|---|
| 1 | Classificação de retornos de radares ionosféricos | Rede Adaline | UCI Ionosphere | [problema1.ipynb](Segunda%20Unidade/Projetos/01-adaline-ionosphere/src/problema1.ipynb) | [relatório](Segunda%20Unidade/Projetos/01-adaline-ionosphere/relatorio.md) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade/blob/main/Segunda%20Unidade/Projetos/01-adaline-ionosphere/src/problema1.ipynb) |
| 2 | Detecção de ataques em redes de computadores | Rede MLP (PyTorch) | NSL-KDD | [problema2.ipynb](Segunda%20Unidade/Projetos/02-mlp-nsl-kdd/src/problema2.ipynb) | [relatório](Segunda%20Unidade/Projetos/02-mlp-nsl-kdd/relatorio.md) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade/blob/main/Segunda%20Unidade/Projetos/02-mlp-nsl-kdd/src/problema2.ipynb) |
| 3 | Classificação de uso e cobertura do solo em imagens de satélite | Rede CNN (PyTorch) | EuroSAT (RGB) | [problema3.ipynb](Segunda%20Unidade/Projetos/03-cnn-eurosat/src/problema3.ipynb) | [relatório](Segunda%20Unidade/Projetos/03-cnn-eurosat/relatorio.md) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade/blob/main/Segunda%20Unidade/Projetos/03-cnn-eurosat/src/problema3.ipynb) |

Enunciados: [Lista de Projetos](Segunda%20Unidade/Listas/Lista%20de%20Projetos.pdf)

## Estrutura

```
Segunda Unidade/
├── Listas/                      enunciado (PDF)
└── Projetos/
    └── 0N-<nome-do-projeto>/
        ├── data/                dataset usado
        ├── src/                 notebook (.ipynb)
        ├── resultados/          gráficos gerados pelo notebook
        └── relatorio.md         análises e respostas
```

## Como executar

### Google Colab

Clique no botão Abrir no Colab do projeto e execute todas as células.
Os notebooks dos problemas 1 e 2 baixam o dataset diretamente deste repositório; o do problema 3 baixa o EuroSAT
pelo `torchvision`. Nos problemas 2 e 3 (PyTorch), use um ambiente com GPU para o treino ficar mais rápido
(Ambiente de execução > Alterar o tipo de ambiente de execução > GPU).

### No próprio computador

Requer Python 3.11 ou superior.

```bash
git clone https://github.com/FredGregorio/Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade.git
cd Disciplina-sistemas-inteligentes-2026.2-Segunda-Unidade
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install notebook
jupyter notebook
```

Para treinar na GPU (placa NVIDIA), instale antes o PyTorch com CUDA, como indicado no repositório da disciplina:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Depois, abra o notebook do projeto em `Segunda Unidade/Projetos/.../src/` e execute as células. Rodando no
computador, o notebook usa o dataset da pasta `data/` e salva os gráficos em `resultados/`.

## Datasets

- Problema 1: [UCI Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere).
- Problema 2: [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) (Canadian Institute for Cybersecurity, UNB),
  obtido pelo [link do Kaggle](https://www.kaggle.com/datasets/hassan06/nslkdd) indicado no enunciado.
- Problema 3: [EuroSAT](https://github.com/phelber/EuroSAT), versão RGB, baixado pelo
  `torchvision.datasets.EuroSAT` (não fica salvo no repositório).
