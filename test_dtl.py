import numpy as np
from src.dtl import entropy, gini

def cek(nama, hasil, harapan):
    ok = abs(hasil - harapan) < 1e-3
    print(f"{'OK  ' if ok else 'GAGAL'} {nama}: {hasil:.3f} (harusnya {harapan})")

cek("entropy [5,5]", entropy(np.array([5, 5])), 1.0)
cek("entropy [10,0]", entropy(np.array([10, 0])), 0.0)
cek("entropy [9,5]", entropy(np.array([9, 5])), 0.940)
cek("entropy [5,3]", entropy(np.array([5, 3])), 0.954)
cek("gini [5,5]", gini(np.array([5, 5])), 0.5)
cek("gini [10,0]", gini(np.array([10, 0])), 0.0)
cek("gini [9,5]", gini(np.array([9, 5])), 0.459)
cek("gini [5,3]", gini(np.array([5, 3])), 0.469)
cek("entropy kosong", entropy(np.array([0, 0])), 0.0)