import numpy as np
from scipy.spatial.distance import cdist


def alternative_silhouette_width_criterion(X, labels, eps=1e-6):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)

    cac_cum = np.unique(labels)
    if len(cac_cum) < 2:
        return None

    dist = cdist(X, X, metric="euclidean")
    so_diem = len(X)

    vi_tri_cum = {cum: np.where(labels == cum)[0] for cum in cac_cum}

    tong_diem = 0.0
    for i in range(so_diem):
        cum_hien_tai = labels[i]
        cung_cum = vi_tri_cum[cum_hien_tai]

        if len(cung_cum) <= 1:
            a_i = 0.0
        else:
            a_i = np.sum(dist[i, cung_cum]) / (len(cung_cum) - 1)

        b_i = float("inf")
        for cum_khac in cac_cum:
            if cum_khac == cum_hien_tai:
                continue
            kc_trung_binh = np.mean(dist[i, vi_tri_cum[cum_khac]])
            if kc_trung_binh < b_i:
                b_i = kc_trung_binh

        tong_diem += b_i / (a_i + eps)

    return float(tong_diem / so_diem)

