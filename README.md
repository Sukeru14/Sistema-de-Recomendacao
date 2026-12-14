# Recomendação de filmes: KNN e SVD implementados do zero

Filtragem colaborativa no MovieLens 100k (100 mil notas, 943 usuários, 1.682 filmes). Implementei do zero, em NumPy e Numba, o KNN baseado em usuário, o KNN baseado em item e o SVD regularizado treinado por SGD, e comparei com o SVD da biblioteca scikit-surprise usando validação cruzada em 5 folds. Trabalho final de disciplina da graduação em Ciência da Computação (UFRRJ).

*Collaborative filtering on MovieLens 100k: user-based KNN, item-based KNN and regularized SVD (SGD) written from scratch in NumPy/Numba, evaluated with 5-fold cross-validation against scikit-surprise. Best RMSE: 0.919 (item-based KNN).*

## Resultados

Média de 5 folds (u1 a u5), menor é melhor:

| Método | RMSE | MAE | Hiperparâmetros |
| --- | --- | --- | --- |
| Baseline (média global) | 1,126 | 0,945 | — |
| User-based KNN (do zero) | 0,937 ± 0,006 | 0,731 | Pearson, k = 30 |
| **Item-based KNN (do zero)** | **0,919 ± 0,006** | **0,718** | Pearson, k = 30 |
| SVD regularizado (do zero), ajustado por busca em grade | 0,925 ± 0,007 | 0,729 | 50 fatores, reg = 0,05, 30 épocas |
| SVD regularizado (do zero), mesmos hiperparâmetros do Surprise | 0,932 ± 0,005 | 0,733 | 20 fatores, reg = 0,02, 30 épocas |
| SVD do scikit-surprise (referência) | 0,930 ± 0,004 | 0,731 | 20 fatores, reg = 0,02, 30 épocas |

- Com os mesmos hiperparâmetros, o SVD feito do zero fica a 0,002 de RMSE da biblioteca, o que valida a implementação. Com a busca em grade de fatores e regularização, ele passa a biblioteca configurada no padrão.
- O item-based KNN teve o menor erro, e todos os métodos reduzem o RMSE entre 17% e 18% em relação à média global.

![Comparação final dos algoritmos](figures/final_comparison.png)

Também medi a qualidade do ranking (Precision@K, Recall@K, NDCG@K, MAP@K), considerando relevantes os filmes com nota ≥ 4 e ordenando os filmes que cada usuário avaliou no conjunto de teste. Com K = 10, o item-based KNN teve NDCG 0,854 e o SVD 0,848. Detalhes em `results/final_ranking_results.json`.

<details>
<summary>Mais gráficos</summary>

![Busca em grade do SVD](figures/grid_search_heatmap.png)
![Curva de aprendizado do SVD](figures/learning_curve_svd.png)
![Sensibilidade ao k nos métodos de memória](figures/sensitivity_k_memory.png)
![RMSE por fold](figures/per_fold_rmse.png)
![Métricas de ranking com K = 10](figures/ranking_bars_k10.png)

</details>

## Estrutura

```
Sistema-de-Recomendacao/
├── data/ml-100k/         MovieLens 100k (baixado por src/download_data.py, fora do Git)
├── src/
│   ├── download_data.py       Baixa o MovieLens 100k do site do GroupLens
│   ├── data_utils.py          Carregamento de dados e construção da matriz usuário-item
│   ├── memory_based.py        User-based KNN e Item-based KNN
│   ├── model_based.py         Regularized SVD via SGD
│   ├── evaluation.py          Métricas (RMSE, MAE) e infraestrutura de cross-validation
│   ├── hyperparam_search.py   Busca de hiperparâmetros um de cada vez (holdout no fold u1)
│   ├── grid_search_svd.py     Busca em grade conjunta (n_factors x reg) para o SVD
│   ├── final_evaluation.py    Avaliação final via 5-fold CV com os melhores hiperparâmetros
│   ├── ranking_evaluation.py        EXTRA: métricas de qualidade da recomendação (Precision@K, Recall@K, NDCG@K, MAP@K)
│   ├── final_ranking_evaluation.py  EXTRA: avaliação final de ranking via 5-fold CV
│   ├── compare_surprise.py    EXTRA: comparação com SVD da biblioteca scikit-surprise
│   └── make_figures.py        Geração de todas as figuras a partir dos resultados salvos
├── results/               Resultados em JSON + logs de execução (.txt)
├── figures/               Gráficos gerados (.pdf e .png)
├── tests/                 Testes com pytest (dados sintéticos, não precisam do dataset)
└── requirements.txt
```

## O que foi implementado do zero vs. via biblioteca

| Algoritmo | Origem |
|---|---|
| User-based KNN (memória) | **Implementado do zero** (numpy) — `memory_based.py` |
| Item-based KNN (memória, extra) | **Implementado do zero** (numpy) — `memory_based.py` |
| Regularized SVD (modelo) | **Implementado do zero** (numpy + numba para acelerar o loop de SGD) — `model_based.py` |
| SVD via scikit-surprise (extra) | **Biblioteca externa**, usado apenas como validação/comparação — `compare_surprise.py` |

## Como executar

```bash
pip install -r requirements.txt

cd src

# 0. Baixa o MovieLens 100k para data/ml-100k
python3 download_data.py

# 1. Busca de hiperparâmetros um-de-cada-vez (holdout no fold u1) — gera results/hp_search_*.json
python3 hyperparam_search.py

# 2. Busca em grade conjunta (n_factors x reg) para o SVD — gera results/grid_search_svd.json
python3 grid_search_svd.py

# 3. Avaliação final via 5-fold CV com os melhores hiperparâmetros — gera results/final_results.json
python3 final_evaluation.py

# 4. (Extra) Comparação com scikit-surprise — gera results/svd_surprise_comparison.json
python3 compare_surprise.py

# 5. (Extra) Avaliação de qualidade de recomendação (ranking) — gera results/final_ranking_results.json
python3 final_ranking_evaluation.py

# 6. Gera todas as figuras a partir dos JSONs em results/
python3 make_figures.py
```


## Testes

```bash
pip install pytest
pytest -q tests
```

Os testes usam dados sintéticos e rodam no GitHub Actions a cada push.

## Dados

O MovieLens 100k é do [GroupLens Research](https://grouplens.org/datasets/movielens/100k/) e não fica neste repositório, porque a licença não permite redistribuí-lo. `src/download_data.py` baixa do site oficial.
