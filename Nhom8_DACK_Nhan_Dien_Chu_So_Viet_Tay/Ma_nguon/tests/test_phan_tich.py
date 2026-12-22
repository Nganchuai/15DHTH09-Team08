"""Kiểm thử các hàm nhỏ của experiments/phan_tich.py."""
import numpy as np

from experiments.phan_tich import bang_chu_so_cum, cap_hay_lan, sai_so_cheo


def test_bang_chu_so_cum():
    y = np.array([0, 0, 1, 1, 1])
    cum = np.array([2, 2, 0, 0, 3])
    b = bang_chu_so_cum(y, cum)
    assert b.shape == (10, 10) and b.sum() == 5
    assert b[0, 2] == 2 and b[1, 0] == 2 and b[1, 3] == 1


def test_cap_hay_lan_bo_duong_cheo_va_xep_giam_dan():
    cm = np.zeros((10, 10), dtype=int)
    np.fill_diagonal(cm, 1000)  # đường chéo rất lớn nhưng phải bị bỏ qua
    cm[5, 8] = 50
    cm[5, 3] = 30
    cm[4, 9] = 40
    assert cap_hay_lan(cm, 3) == [(5, 8), (4, 9), (5, 3)]


def test_sai_so_cheo():
    # 4 ảnh chữ số 0; sai số trên lớp 0 (cột 0) và lớp 1 (cột 1)
    E = np.zeros((6, 10))
    y = np.array([0, 0, 0, 0, 1, 1])
    E[:4, 0] = [1.0, 1.0, 1.0, 1.0]
    E[:4, 1] = [2.0, 2.0, 0.5, 4.0]
    ea, eb, ty_so, thang = sai_so_cheo(E, y, 0, 1)
    assert ea == 1.0 and abs(eb - 2.125) < 1e-12
    assert abs(ty_so - 2.125) < 1e-12 and thang == 0.25
