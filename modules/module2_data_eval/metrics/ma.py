import numpy as np
from scipy.optimize import linear_sum_assignment


def mean_accuracy(true_labels, pred_labels):
    true_labels = np.asarray(true_labels)
    pred_labels = np.asarray(pred_labels)
    N = len(true_labels)
    if N == 0:
        return None

    cac_lop_that = np.unique(true_labels)
    cac_cum_du_doan = np.unique(pred_labels)

    bang = np.zeros((len(cac_lop_that), len(cac_cum_du_doan)), dtype=int)
    for i, lop in enumerate(cac_lop_that):
        for j, cum in enumerate(cac_cum_du_doan):
            bang[i, j] = np.sum((true_labels == lop) & (pred_labels == cum))

    hang, cot = linear_sum_assignment(-bang)
    so_diem_dung = int(bang[hang, cot].sum())

    return float(so_diem_dung / N)