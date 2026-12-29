import numpy as np

def pbm_index(X, labels):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)

    cac_cum = np.unique(labels)
    so_cum = len(cac_cum)
    if so_cum < 2:
        return None

    tam_chung = np.mean(X, axis=0)
    E_1 = float(np.sum(np.linalg.norm(X - tam_chung, axis=1)))

    tam_cum = []
    E_C = 0.0
    for cum in cac_cum:
        diem_trong_cum = X[labels == cum]
        tam = np.mean(diem_trong_cum, axis=0)
        tam_cum.append(tam)
        E_C += float(np.sum(np.linalg.norm(diem_trong_cum - tam, axis=1)))

    if E_C <= 1e-12:
        return None

    D_C = 0.0
    for j in range(so_cum):
        for k in range(j + 1, so_cum):
            kc = float(np.linalg.norm(tam_cum[j] - tam_cum[k]))
            if kc > D_C:
                D_C = kc

    return float(((1.0 / so_cum) * (E_1 / E_C) * D_C) ** 2)


