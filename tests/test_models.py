import numpy as np
import pandas as pd

from data_utils import build_user_item_matrix
from evaluation import df_to_zero_indexed_triples, mae, rmse
from memory_based import MemoryBasedCF
from model_based import RegularizedSVD
from ranking_evaluation import average_precision_at_k, ndcg_at_k, precision_recall_at_k


def _ratings_sinteticos(n_users=60, n_items=40, n_factors=3, densidade=0.4, seed=0):
    """Notas geradas por um modelo de fatores latentes conhecido, para o teste ter sinal real."""
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 1, (n_users, n_factors))
    Q = rng.normal(0, 1, (n_items, n_factors))
    notas = np.clip(np.rint(3 + P @ Q.T), 1, 5)
    linhas = [
        (u + 1, i + 1, notas[u, i], 0)
        for u in range(n_users)
        for i in range(n_items)
        if rng.random() < densidade
    ]
    return pd.DataFrame(linhas, columns=["user_id", "item_id", "rating", "timestamp"])


def test_metricas_de_erro():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0
    assert mae([1, 3], [2, 2]) == 1.0
    assert np.isclose(rmse([0, 0], [3, 4]), np.sqrt(12.5))


def test_svd_aprende_melhor_que_a_media_global():
    df = _ratings_sinteticos()
    triples = df_to_zero_indexed_triples(df)
    modelo = RegularizedSVD(n_factors=3, n_epochs=40, lr=0.01, reg=0.02).fit(triples, 60, 40)

    pred = [modelo.predict(int(u), int(i)) for u, i, _ in triples]
    baseline = np.full(len(triples), triples[:, 2].mean())

    assert rmse(triples[:, 2], pred) < rmse(triples[:, 2], baseline)
    assert modelo.train_rmse_history_[-1] < modelo.train_rmse_history_[0]


def test_previsoes_ficam_entre_1_e_5():
    df = _ratings_sinteticos()
    triples = df_to_zero_indexed_triples(df)
    svd = RegularizedSVD(n_factors=3, n_epochs=5).fit(triples, 60, 40)
    knn = MemoryBasedCF(mode="item", similarity="pearson", k=10).fit(build_user_item_matrix(df, 60, 40))

    for u in range(0, 60, 7):
        for i in range(0, 40, 5):
            assert 1.0 <= svd.predict(u, i) <= 5.0
            assert 1.0 <= knn.predict(u, i) <= 5.0


def test_usuario_desconhecido_recebe_a_media_global():
    df = _ratings_sinteticos()
    triples = df_to_zero_indexed_triples(df)
    svd = RegularizedSVD(n_factors=3, n_epochs=2).fit(triples, 60, 40)
    assert svd.predict(999, 0) == float(np.clip(svd.global_mean_, 1.0, 5.0))


def test_metricas_de_ranking():
    relevantes = {1, 2}
    assert ndcg_at_k([1, 2, 3], relevantes, 3) == 1.0
    assert ndcg_at_k([3, 1, 2], relevantes, 3) < 1.0
    assert precision_recall_at_k([1, 3, 2], relevantes, 2) == (0.5, 0.5)
    assert average_precision_at_k([1, 2, 3], relevantes, 2) == 1.0
