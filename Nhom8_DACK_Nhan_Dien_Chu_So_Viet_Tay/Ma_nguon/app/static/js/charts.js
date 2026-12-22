/* Khởi tạo và cập nhật biểu đồ bằng Plotly.js (file TẢI VỀ trong static/js/, không dùng CDN). */
(function () {
  'use strict';

  const THIEU_PLOTLY = 'Thiếu file static/js/plotly.min.js nên chưa vẽ được biểu đồ. Xem README_APP.md để chép file này vào.';
  const MAU = ['#1f4e9c', '#b35c00', '#2a7a4b', '#a3180f', '#6b3fa0', '#00798c', '#555555', '#8c564b', '#b3008b', '#6b6b00'];
  const NET = ['solid', 'dash', 'dot'];   // kèm kiểu nét để không chỉ phân biệt bằng màu

  function veBieuDoPhanBo(phanTu, tk) {
    if (typeof Plotly === 'undefined') {
      phanTu.textContent = THIEU_PLOTLY;
      return;
    }
    const chuSo = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    const dl = [
      { x: chuSo, y: tk.phan_bo_lop.huan_luyen, type: 'bar', name: 'Huấn luyện', marker: { color: '#1f4e9c' } },
      { x: chuSo, y: tk.phan_bo_lop.kiem_dinh, type: 'bar', name: 'Kiểm định', marker: { color: '#b35c00' } },
      { x: chuSo, y: tk.phan_bo_lop.kiem_tra, type: 'bar', name: 'Kiểm tra', marker: { color: '#2a7a4b' } },
    ];
    const boCuc = {
      title: { text: 'Số ảnh mỗi chữ số theo từng tập' },
      barmode: 'group',
      xaxis: { title: { text: 'Chữ số (nhãn lớp)' }, dtick: 1 },
      yaxis: { title: { text: 'Số ảnh (ảnh)' } },
      legend: { orientation: 'h', y: -0.25 },
      margin: { t: 50, r: 20, b: 80, l: 70 },
      font: { size: 13 },
    };
    Plotly.newPlot(phanTu, dl, boCuc, { responsive: true, displaylogo: false });
  }

  function vachK(k) {
    return {
      shapes: [{ type: 'line', x0: k, x1: k, y0: 0, y1: 1, yref: 'paper', line: { color: '#000000', width: 2, dash: 'dashdot' } }],
      annotations: [{ x: k, y: 1, yref: 'paper', text: 'k = ' + k, showarrow: false, yanchor: 'bottom', font: { size: 13 } }],
    };
  }

  // gtkd: mảng 10 x n giá trị kỳ dị (hàng = chữ số). Vạch dọc đánh dấu k hiện tại.
  function veBieuDoPho(phanTu, gtkd, k) {
    if (typeof Plotly === 'undefined') {
      phanTu.textContent = THIEU_PLOTLY;
      return;
    }
    const dl = gtkd.map(function (s, c) {
      return { x: s.map(function (_, i) { return i + 1; }), y: s, type: 'scatter', mode: 'lines', name: 'chữ số ' + c,
               line: { color: MAU[c], dash: NET[c % 3], width: 2 } };
    });
    const boCuc = Object.assign({
      title: { text: 'Phổ giá trị kỳ dị của từng chữ số' },
      xaxis: { title: { text: 'Chỉ số giá trị kỳ dị (thứ tự giảm dần)' } },
      yaxis: { title: { text: 'Giá trị kỳ dị (không đơn vị, thang log)' }, type: 'log' },
      legend: { orientation: 'h', y: -0.3 },
      margin: { t: 60, r: 20, b: 90, l: 80 },
      font: { size: 13 },
    }, vachK(k));
    Plotly.newPlot(phanTu, dl, boCuc, { responsive: true, displaylogo: false });
  }

  function capNhatVachK(phanTu, k) {
    if (typeof Plotly === 'undefined' || !phanTu.data) return;
    Plotly.relayout(phanTu, vachK(k));
  }


  const KY_HIEU = ['circle', 'square', 'diamond', 'cross', 'x', 'triangle-up', 'triangle-down', 'star', 'pentagon', 'hexagon'];
  const CAU_HINH = { responsive: true, displaylogo: false };
  const phanTramDinh = function (x) { return (x * 100).toFixed(2).replace('.', ',') + '%'; };

  // Cột ngang: độ chính xác các mô hình kèm thanh sai số (độ lệch chuẩn)
  function veBieuDoCot(phanTu, hang, khoa) {
    if (typeof Plotly === 'undefined') { phanTu.textContent = THIEU_PLOTLY; return; }
    const ten = hang.map(function (r) { return r.ten + (r.cau_hinh ? ' [' + r.cau_hinh + ']' : ''); });
    const dl = [{
      type: 'bar', orientation: 'h', y: ten, x: hang.map(function (r) { return r[khoa].mean * 100; }),
      error_x: { type: 'data', array: hang.map(function (r) { return r[khoa].std * 100; }), visible: true },
      marker: { color: '#1f4e9c' }, name: 'Độ chính xác',
      text: hang.map(function (r) { return phanTramDinh(r[khoa].mean); }), textposition: 'outside', cliponaxis: false,
    }];
    Plotly.newPlot(phanTu, dl, {
      title: { text: 'Độ chính xác trung bình ± độ lệch chuẩn' },
      xaxis: { title: { text: 'Độ chính xác (%)' }, range: [0, 112] },
      yaxis: { title: { text: 'Mô hình' }, automargin: true, autorange: 'reversed' },
      margin: { t: 50, r: 30, b: 60, l: 20 }, font: { size: 13 },
    }, CAU_HINH);
  }

  // Đường theo k có dải ± độ lệch chuẩn; baseline là đường ngang; live là điểm đo trực tiếp ở k hiện tại
  function veBieuDoDuongK(phanTu, dc, baseline, khoa, live) {
    if (typeof Plotly === 'undefined') { phanTu.textContent = THIEU_PLOTLY; return; }
    const kieu = { svd_tung_lop: ['#1f4e9c', 'rgba(31,78,156,0.25)', 'circle', 'solid'],
                   pca_chung_tam_lop: ['#b35c00', 'rgba(179,92,0,0.25)', 'square', 'dash'] };
    const dl = [];
    Object.keys(dc).forEach(function (mh) {
      const d = dc[mh], m = d[khoa].mean, s = d[khoa].std, k = kieu[mh];
      dl.push({ x: d.k, y: m.map(function (v, i) { return (v - s[i]) * 100; }), mode: 'lines', line: { width: 0 }, showlegend: false, hoverinfo: 'skip', type: 'scatter' });
      dl.push({ x: d.k, y: m.map(function (v, i) { return (v + s[i]) * 100; }), mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: k[1], showlegend: false, hoverinfo: 'skip', type: 'scatter' });
      dl.push({ x: d.k, y: m.map(function (v) { return v * 100; }), mode: 'lines+markers', type: 'scatter', name: d.ten,
                line: { color: k[0], dash: k[3], width: 2 }, marker: { symbol: k[2], size: 8, color: k[0] } });
    });
    const duongNgang = [];
    (baseline || []).forEach(function (b, i) {
      duongNgang.push({ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: b.y * 100, y1: b.y * 100, line: { color: '#555555', width: 1.5, dash: ['dot', 'dashdot', 'longdash'][i % 3] } });
    });
    const chuThich = (baseline || []).map(function (b) {
      return { xref: 'paper', x: 1, y: b.y * 100, xanchor: 'right', yanchor: 'bottom', text: b.ten, showarrow: false, font: { size: 11 } };
    });
    if (live) {
      dl.push({ x: [live.k], y: [live.svd * 100], mode: 'markers', type: 'scatter', name: 'Đo trực tiếp: SVD từng lớp (k=' + live.k + ')',
                marker: { symbol: 'star', size: 16, color: '#1f4e9c', line: { color: '#000', width: 1.5 } } });
      dl.push({ x: [live.k], y: [live.pca * 100], mode: 'markers', type: 'scatter', name: 'Đo trực tiếp: PCA chung (k=' + live.k + ')',
                marker: { symbol: 'star-diamond', size: 16, color: '#b35c00', line: { color: '#000', width: 1.5 } } });
    }
    Plotly.newPlot(phanTu, dl, {
      title: { text: 'Độ chính xác theo số chiều k' },
      xaxis: { title: { text: 'Số chiều k (thang log)' }, type: 'log', tickvals: dc.svd_tung_lop.k, ticktext: dc.svd_tung_lop.k.map(String) },
      yaxis: { title: { text: 'Độ chính xác (%)' }, range: [0, 100] },
      shapes: duongNgang, annotations: chuThich,
      legend: { orientation: 'h', y: -0.28 }, margin: { t: 50, r: 20, b: 110, l: 70 }, font: { size: 13 },
    }, CAU_HINH);
  }

  // Phân tán 2D: mỗi chữ số một màu VÀ một ký hiệu riêng
  function veBieuDoPhanTan(phanTu, du) {
    if (typeof Plotly === 'undefined') { phanTu.textContent = THIEU_PLOTLY; return; }
    const dl = [];
    for (let c = 0; c < 10; c++) {
      const x = [], y = [];
      du.nhan.forEach(function (n, i) { if (n === c) { x.push(du.x[i]); y.push(du.y[i]); } });
      dl.push({ x: x, y: y, mode: 'markers', type: 'scatter', name: 'chữ số ' + c,
                marker: { symbol: KY_HIEU[c], size: 6, color: MAU[c], opacity: 0.75 } });
    }
    Plotly.newPlot(phanTu, dl, {
      title: { text: 'Mỗi chấm là một ảnh (3.000 ảnh huấn luyện)' },
      xaxis: { title: { text: 'Thành phần ' + du.truc_x + ' (' + (du.ty_le_x * 100).toFixed(1) + '% phương sai)' }, zeroline: true },
      yaxis: { title: { text: 'Thành phần ' + du.truc_y + ' (' + (du.ty_le_y * 100).toFixed(1) + '% phương sai)' }, zeroline: true },
      legend: { orientation: 'h', y: -0.3 }, margin: { t: 50, r: 20, b: 100, l: 70 }, font: { size: 13 },
    }, CAU_HINH);
  }

  // Tích luỹ: PCA chung (nét đậm) và năng lượng của từng chữ số, vạch dọc ở k
  function veBieuDoTichLuy(phanTu, du) {
    if (typeof Plotly === 'undefined') { phanTu.textContent = THIEU_PLOTLY; return; }
    const x = du.pca_tich_luy.map(function (_, i) { return i + 1; });
    const dl = [{ x: x, y: du.pca_tich_luy, mode: 'lines', type: 'scatter', name: 'PCA chung (phương sai)', line: { color: '#000000', width: 4 } }];
    (du.nang_luong_lop || []).forEach(function (v, c) {
      dl.push({ x: x, y: v, mode: 'lines', type: 'scatter', name: 'chữ số ' + c, line: { color: MAU[c], dash: NET[c % 3], width: 1.5 } });
    });
    Plotly.newPlot(phanTu, dl, Object.assign({
      title: { text: 'Tỉ lệ giữ lại theo số thành phần' },
      xaxis: { title: { text: 'Số thành phần k' } },
      yaxis: { title: { text: 'Phương sai / năng lượng tích luỹ (tỉ lệ 0-1)' }, range: [0, 1.02] },
      legend: { orientation: 'h', y: -0.3 }, margin: { t: 60, r: 20, b: 100, l: 70 }, font: { size: 13 },
    }, vachK(du.k)), CAU_HINH);
  }


  // Ma trận nhầm lẫn 10x10 tương tác: màu = % ảnh của chữ số thật, ô ghi số ảnh, di chuột xem chi tiết
  function veMaTranNhamLan(phanTu, cm) {
    if (typeof Plotly === 'undefined') { phanTu.textContent = THIEU_PLOTLY; return; }
    const hang = cm.map(function (h) { return h.reduce(function (a, b) { return a + b; }, 0) || 1; });
    const z = cm.map(function (h, i) { return h.map(function (v) { return v / hang[i] * 100; }); });
    const chuSo = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    Plotly.newPlot(phanTu, [{
      type: 'heatmap', x: chuSo, y: chuSo, z: z, text: cm, texttemplate: '%{text}', colorscale: 'Blues', zmin: 0, zmax: 100,
      customdata: cm, colorbar: { title: { text: '% ảnh của chữ số thật' } },
      hovertemplate: 'Chữ số thật %{y} bị đoán là %{x}<br>%{customdata} ảnh (%{z:.1f}% của chữ số thật)<extra></extra>',
    }], {
      title: { text: 'Ma trận nhầm lẫn (hàng: chữ số thật, cột: chữ số dự đoán)' },
      xaxis: { title: { text: 'Chữ số dự đoán' }, dtick: 1, side: 'bottom' },
      yaxis: { title: { text: 'Chữ số thật' }, dtick: 1, autorange: 'reversed' },
      margin: { t: 60, r: 20, b: 70, l: 70 }, font: { size: 13 },
    }, CAU_HINH);
  }

  window.BieuDo = { veBieuDoPhanBo: veBieuDoPhanBo, veBieuDoPho: veBieuDoPho, capNhatVachK: capNhatVachK,
                    veBieuDoCot: veBieuDoCot, veBieuDoDuongK: veBieuDoDuongK, veBieuDoPhanTan: veBieuDoPhanTan, veBieuDoTichLuy: veBieuDoTichLuy, veMaTranNhamLan: veMaTranNhamLan };
})();
