import numpy as np

def davies_bouldin_index(X, labels):
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)

    cac_cum = np.unique(labels)
    so_cum = len(cac_cum)
    if so_cum < 2:
        return None

    tam_cum = []
    d_bar = []
    for cum in cac_cum:
        diem_trong_cum = X[labels == cum]
        tam = np.mean(diem_trong_cum, axis=0)
        ban_kinh = np.mean(np.linalg.norm(diem_trong_cum - tam, axis=1))
        tam_cum.append(tam)
        d_bar.append(ban_kinh)

    danh_sach_Dj = []
    for j in range(so_cum):
        max_ty_le = 0.0
        for k in range(so_cum):
            if j == k:
                continue
            khoang_cach_tam = np.linalg.norm(tam_cum[j] - tam_cum[k])
            if khoang_cach_tam <= 1e-12:
                return None
            ty_le = (d_bar[j] + d_bar[k]) / khoang_cach_tam
            if ty_le > max_ty_le:
                max_ty_le = ty_le
        danh_sach_Dj.append(max_ty_le)

    return float(np.mean(danh_sach_Dj))
    
if __name__ == "__main__":
    X_mau = [[0, 0], [0.2, 0.1], [0.1, 0.2], [5, 5], [5.2, 5.1], [5.1, 5.2]]
    nhan_mau = [0, 0, 0, 1, 1, 1]
    print("DB Index =", round(davies_bouldin_index(X_mau, nhan_mau), 4))
