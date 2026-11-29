EuroSAT (versão RGB) - Helber et al. (2019), imagens do satélite Sentinel-2 (Copernicus)

Repositório original: https://github.com/phelber/EuroSAT

O dataset não fica salvo neste repositório (são 27.000 imagens, cerca de 90 MB).
O notebook usa a classe torchvision.datasets.EuroSAT, que baixa o arquivo
EuroSAT.zip e o extrai em data/eurosat/2750/ na primeira execução (com
verificação de MD5). A pasta data/eurosat/ está no .gitignore.

Conteúdo: 27.000 imagens RGB de 64 x 64 pixels (10 m por pixel), em 10 classes:
AnnualCrop (3.000), Forest (3.000), HerbaceousVegetation (3.000), Highway (2.500),
Industrial (2.500), Pasture (2.000), PermanentCrop (2.500), Residential (3.000),
River (2.500) e SeaLake (3.000).
