"""Kiểm tra tỉ lệ tương phản màu (WCAG) của bảng màu trong app/static/css/style.css.

Chữ thường cần >= 4,5:1 (mức AA); đối tượng đồ hoạ (cột biểu đồ, viền) cần >= 3:1.
Kết quả lưu vào results/tuong_phan.md để ghi vào báo cáo.

  python analysis/kiem_tra_tuong_phan.py
"""
import re
import sys
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
CSS = GOC / "app" / "static" / "css" / "style.css"


def doc_bien():
    return {k: v for k, v in re.findall(r"--([a-z\-]+):\s*(#[0-9a-fA-F]{6})", CSS.read_text(encoding="utf-8"))}


def do_sang(hex_mau):
    r, g, b = (int(hex_mau[i:i + 2], 16) / 255 for i in (1, 3, 5))
    tuyen_tinh = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * tuyen_tinh(r) + 0.7152 * tuyen_tinh(g) + 0.0722 * tuyen_tinh(b)


def ti_le(a, b):
    la, lb = sorted((do_sang(a), do_sang(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


if __name__ == "__main__":
    v = doc_bien()
    cap = [  # (mô tả, chữ/màu trước, nền, ngưỡng)
        ("Chữ chính trên nền trang", v["chu"], v["nen"], 4.5),
        ("Chữ chính trên nền phụ", v["chu"], v["nen-phu"], 4.5),
        ("Chữ phụ trên nền trang", v["chu-phu"], v["nen"], 4.5),
        ("Chữ phụ trên nền phụ", v["chu-phu"], v["nen-phu"], 4.5),
        ("Chữ trắng trên nút / tab đang chọn", v["chu-tren-chinh"], v["chinh"], 4.5),
        ("Liên kết (tab, tóm tắt) trên nền trang", v["chinh"], v["nen"], 4.5),
        ("Liên kết trên nền phụ (khi rê chuột)", v["chinh"], v["nen-phu"], 4.5),
        ("Thông báo lỗi", v["loi"], v["nen-loi"], 4.5),
        ("Thông báo thành công", v["thanh-cong"], v["nen-thanh-cong"], 4.5),
        ("Viền khung trên nền trang (đồ hoạ)", v["vien"], v["nen"], 3.0),
        ("Cột biểu đồ: Huấn luyện (đồ hoạ)", "#1f4e9c", v["nen"], 3.0),
        ("Cột biểu đồ: Kiểm định (đồ hoạ)", "#b35c00", v["nen"], 3.0),
        ("Cột biểu đồ: Kiểm tra (đồ hoạ)", "#2a7a4b", v["nen"], 3.0),
    ]
    # mười đường của biểu đồ phổ giá trị kỳ dị (đọc từ charts.js để luôn khớp với giao diện)
    charts = (GOC / "app" / "static" / "js" / "charts.js").read_text(encoding="utf-8")
    mau_pho = re.findall(r"#[0-9a-fA-F]{6}", re.search(r"const MAU = \[(.*?)\];", charts, re.S).group(1))
    cap += [(f"Đường phổ giá trị kỳ dị, chữ số {i} (đồ hoạ)", m, v["nen"], 3.0) for i, m in enumerate(mau_pho)]
    dong = ["| Cặp màu | Màu trước | Nền | Tỉ lệ | Ngưỡng | Kết quả |", "|---|---|---|---|---|---|"]
    tat_ca_dat = True
    for ten, a, b, nguong in cap:
        r = ti_le(a, b)
        dat = r >= nguong
        tat_ca_dat &= dat
        dong.append(f"| {ten} | {a} | {b} | {r:.2f}:1 | {nguong}:1 | {'ĐẠT' if dat else 'KHÔNG ĐẠT'} |")
    van_ban = "\n".join(dong)
    print(van_ban)
    (GOC / "results").mkdir(exist_ok=True)
    (GOC / "results" / "tuong_phan.md").write_text(van_ban + "\n", encoding="utf-8")
    print("\nĐã lưu results/tuong_phan.md.", "Mọi cặp màu đều đạt." if tat_ca_dat else "CÓ CẶP KHÔNG ĐẠT, hãy đổi màu trong style.css.")
    sys.exit(0 if tat_ca_dat else 1)
