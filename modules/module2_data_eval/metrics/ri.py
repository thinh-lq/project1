import numpy as np

def _so_cap(k):
    return k * (k - 1) // 2


def rand_index(true_labels, pred_labels):
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)
    N = len(true_labels)
    if N < 2:
        return None

    cac_lop_that = np.unique(true_labels)
    cac_cum_du_doan = np.unique(pred_labels)

    bang = np.zeros((len(cac_lop_that), len(cac_cum_du_doan)), dtype=int)
    for i, lop in enumerate(cac_lop_that):
        for j, cum in enumerate(cac_cum_du_doan):
            bang[i, j] = np.sum((true_labels == lop) & (pred_labels == cum))

    tong_cap = _so_cap(N)
    f11 = int(sum(_so_cap(int(o)) for o in bang.ravel()))
    cung_lop_that = int(sum(_so_cap(int(s)) for s in np.sum(bang, axis=1)))
    cung_cum_du_doan = int(sum(_so_cap(int(s)) for s in np.sum(bang, axis=0)))

    f10 = cung_lop_that - f11
    f01 = cung_cum_du_doan - f11
    f00 = tong_cap - (f11 + f10 + f01)

    return float((f11 + f00) / tong_cap)