"""Xử lý ảnh đầu vào của ứng dụng (chữ số người dùng vẽ tay)."""
import numpy as np


def can_giua_theo_khoi_tam(anh):
    """Dịch ảnh 28x28 (784 số) sao cho khối tâm cường độ nằm giữa khung.

    MNIST được chuẩn bị đúng như vậy (chữ số nằm giữa theo khối tâm), nên ảnh vẽ tay
    cần căn giữa tương tự thì mới so sánh được với dữ liệu huấn luyện.
    """
    im = np.asarray(anh, dtype=np.float64).reshape(28, 28)
    tong = im.sum()
    if tong <= 1e-9:
        return im.ravel().copy()
    chi_so = np.arange(28)
    cy = (im.sum(axis=1) * chi_so).sum() / tong
    cx = (im.sum(axis=0) * chi_so).sum() / tong
    dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
    ra = np.zeros_like(im)
    ra[max(0, dy):min(28, 28 + dy), max(0, dx):min(28, 28 + dx)] = \
        im[max(0, -dy):min(28, 28 - dy), max(0, -dx):min(28, 28 - dx)]
    return ra.ravel()
