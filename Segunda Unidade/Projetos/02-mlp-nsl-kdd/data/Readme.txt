NSL-KDD - Canadian Institute for Cybersecurity (University of New Brunswick)

Fonte usada: https://www.kaggle.com/datasets/hassan06/nslkdd (link do enunciado)
Página original: https://www.unb.ca/cic/datasets/nsl.html

Arquivos:
- KDDTrain+.txt: 125.973 conexões (67.343 normais e 58.630 ataques de 23 tipos)
- KDDTest+.txt:   22.544 conexões (9.711 normais e 12.833 ataques de 38 tipos,
                  17 deles ausentes do treino)

Cada linha tem 43 campos separados por vírgula e sem cabeçalho: 41 atributos
(38 numéricos e 3 categóricos: protocol_type, service e flag), o tipo de
ataque (attack_type, "normal" para conexões normais) e o nível de dificuldade
(difficulty_level, descartado no projeto). Os nomes das colunas estão no
enunciado e no notebook.
