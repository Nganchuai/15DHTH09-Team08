"""Kiểm thử các hàm nhỏ của experiments/chay.py."""
import numpy as np

from experiments.chay import k_theo_nang_luong, ma_tran_nham_lan


def test_k_theo_nang_luong_dung_nguong():
    rng = np.random.default_rng(0)
    danh_sach_s = [np.sort(rng.random(50) * (c + 1))[::-1] for c in range(10)]
    ks = k_theo_nang_luong(danh_sach_s, nguong=0.9, k_toi_da=80)
    for s, k in zip(danh_sach_s, ks):
        nl = np.cumsum(s ** 2) / np.sum(s ** 2)
        assert nl[k - 1] >= 0.9           # k đủ để giữ 90% năng lượng
        assert k == 1 or nl[k - 2] < 0.9  # và là k NHỎ NHẤT như vậy


def test_k_bi_chan_boi_k_toi_da():
    assert k_theo_nang_luong([np.ones(200)], nguong=0.9, k_toi_da=80)[0] == 80


def test_ma_tran_nham_lan():
    y = np.array([0, 1, 1, 2])
    y_hat = np.array([0, 1, 2, 2])
    cm = ma_tran_nham_lan(y, y_hat)
    assert cm.shape == (10, 10) and cm.sum() == 4
    assert cm[1, 2] == 1 and np.trace(cm) == 3
