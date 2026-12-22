/* Điều hướng 6 màn hình, gọi API, xử lý ba trạng thái (đang tải, thành công, lỗi). Không dùng alert(). */
(function () {
  'use strict';

  const khoiTao = {};     // màn hình -> hàm khởi tạo (chạy lần đầu khi mở màn hình)
  const daKhoiTao = {};
  const $ = function (id) { return document.getElementById(id); };

  // ---------- trạng thái tải / thành công / lỗi ----------
  function hienTrangThai(phanTu, kieu, noiDung, thuLai) {
    phanTu.className = 'trang-thai ' + kieu;
    phanTu.textContent = noiDung;
    if (kieu === 'loi' && thuLai) {
      const nut = document.createElement('button');
      nut.type = 'button';
      nut.className = 'nut';
      nut.textContent = 'Thử lại';
      nut.addEventListener('click', thuLai);
      phanTu.appendChild(nut);
    }
  }

  async function goiApi(url, phanTuTrangThai, thuLai, tuyChon) {
    hienTrangThai(phanTuTrangThai, 'dang-tai', 'Đang tải…');
    try {
      const res = await fetch(url, tuyChon);
      if (!res.ok) {
        let chiTiet = '';
        try { const j = await res.json(); chiTiet = typeof j.detail === 'string' ? j.detail : ''; } catch (e) { /* bỏ qua */ }
        throw new Error(chiTiet || ('Máy chủ trả về lỗi ' + res.status + ' khi gọi ' + url));
      }
      const du = await res.json();
      hienTrangThai(phanTuTrangThai, 'thanh-cong', '✓ Đã tải xong lúc ' + new Date().toLocaleTimeString('vi-VN'));
      return du;
    } catch (loi) {
      const khongKetNoi = loi && loi.name === 'TypeError';   // fetch báo TypeError khi không nối được máy chủ
      hienTrangThai(phanTuTrangThai, 'loi',
        khongKetNoi ? 'Không kết nối được máy chủ. Hãy kiểm tra lệnh uvicorn còn đang chạy.' : loi.message, thuLai);
      throw loi;
    }
  }

  function guiJson(du) {
    return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(du) };
  }
  function dinhDang(n) { return Number(n).toLocaleString('vi-VN'); }
  function phanTram(x) { return (x * 100).toFixed(2).replace('.', ',') + '%'; }
  function troChoi(f, ms) {
    let h = null;
    return function () { clearTimeout(h); h = setTimeout(f, ms); };
  }

  // ---------- điều hướng ----------
  function hienManHinh() {
    const ten = (location.hash || '#man1').slice(1);
    const hopLe = $(ten) ? ten : 'man1';
    document.querySelectorAll('.man-hinh').forEach(function (m) { m.hidden = (m.id !== hopLe); });
    document.querySelectorAll('.tab').forEach(function (t) {
      if (t.dataset.man === hopLe) t.setAttribute('aria-current', 'page');
      else t.removeAttribute('aria-current');
    });
    if (khoiTao[hopLe] && !daKhoiTao[hopLe]) {
      daKhoiTao[hopLe] = true;
      khoiTao[hopLe]();
    }
  }

  // =====================================================================
  // Màn hình 1: tổng quan bài toán và dữ liệu
  // =====================================================================
  function veBangKiemKe(tk) {
    const hang = [
      ['Bộ dữ liệu', tk.ten_bo_du_lieu],
      ['Số mẫu (dòng)', dinhDang(tk.so_dong)],
      ['Số đặc trưng (cột)', dinhDang(tk.so_cot) + ' điểm ảnh (28×28)'],
      ['Kiểu dữ liệu', tk.kieu_du_lieu],
      ['Số ô khuyết', dinhDang(tk.o_khuyet)],
      ['Số bản ghi trùng hoàn toàn', dinhDang(tk.ban_ghi_trung)],
      ['Điểm ảnh luôn bằng 0', tk.diem_anh_luon_0 + ' / ' + tk.so_cot],
      ['Số lớp', tk.so_lop],
      ['Chia dữ liệu', 'huấn luyện ' + dinhDang(tk.chia.huan_luyen) + ' · kiểm định ' +
        dinhDang(tk.chia.kiem_dinh) + ' · kiểm tra ' + dinhDang(tk.chia.kiem_tra)],
      ['Đối chiếu với đề tài (70.000 × 784, 10 lớp)', tk.khop_de_tai ? 'Khớp' : 'Chênh lệch, xem báo cáo'],
    ];
    const tbody = document.querySelector('#bang-kiem-ke tbody');
    tbody.textContent = '';
    hang.forEach(function (h) {
      const tr = document.createElement('tr');
      h.forEach(function (o, i) {
        const td = document.createElement(i === 0 ? 'th' : 'td');
        if (i === 0) td.scope = 'row';
        td.textContent = o;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  function veMau(m) {
    const fig = document.createElement('figure');
    fig.className = 'mau';
    const canvas = document.createElement('canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Ảnh chữ số viết tay, nhãn ' + m.nhan);
    CanvasAnh.veAnh28(canvas, m.anh);
    const cap = document.createElement('figcaption');
    cap.textContent = 'Nhãn: ' + m.nhan;
    const chiTiet = document.createElement('details');
    const sum = document.createElement('summary');
    sum.textContent = '784 giá trị';
    const pre = document.createElement('pre');
    const dong = [];
    for (let r = 0; r < 28; r++) {
      dong.push(m.anh.slice(r * 28, r * 28 + 28).map(function (v) { return String(v).padStart(3, ' '); }).join(' '));
    }
    pre.textContent = dong.join('\n');
    chiTiet.appendChild(sum);
    chiTiet.appendChild(pre);
    fig.appendChild(canvas);
    fig.appendChild(cap);
    fig.appendChild(chiTiet);
    return fig;
  }

  async function taiMau(hat) {
    const luoi = $('luoi-mau');
    const url = '/api/mau?so_luong=10' + (hat !== undefined ? '&hat=' + hat : '');
    try {
      const du = await goiApi(url, $('tt-mau'), function () { taiMau(hat); });
      luoi.textContent = '';
      du.mau.forEach(function (m) { luoi.appendChild(veMau(m)); });
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function taiThongKe() {
    try {
      const tk = await goiApi('/api/thong_ke', $('tt-thong-ke'), taiThongKe);
      veBangKiemKe(tk);
      BieuDo.veBieuDoPhanBo($('bieu-do-phan-bo'), tk);
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  khoiTao.man1 = function () {
    taiThongKe();
    taiMau();
    $('nut-mau-khac').addEventListener('click', function () { taiMau(Math.floor(Math.random() * 1e9)); });
  };

  // =====================================================================
  // Màn hình 6: vẽ chữ số và mười ảnh dựng lại
  // =====================================================================
  const m6 = { cheDo: 'svd_tung_lop', k: 20, anh: null, canGiua: true, dem: 0 };

  function kHopLe(v) {
    const n = parseInt(v, 10);
    return Math.max(1, Math.min(80, isNaN(n) ? 20 : n));
  }
  function mangKRieng() {
    return Array.from(document.querySelectorAll('#o-k-rieng input')).map(function (i) { return kHopLe(i.value); });
  }
  function dungKRieng() { return $('dung-k-rieng').checked && m6.cheDo === 'svd_tung_lop'; }
  function mangKHienTai() { return dungKRieng() ? mangKRieng() : new Array(10).fill(m6.k); }

  function veHang(du) {
    const hang = $('hang-dung-lai');
    hang.textContent = '';
    const pca = du.che_do === 'pca_chung';
    for (let c = 0; c < 10; c++) {
      const fig = document.createElement('figure');
      fig.className = 'o-dung-lai' + (c === du.du_doan ? ' du-doan' : '');
      const cv = document.createElement('canvas');
      cv.setAttribute('role', 'img');
      cv.setAttribute('aria-label', (pca ? 'Tâm lớp của chữ số ' : 'Ảnh dựng lại trên không gian con của chữ số ') + c);
      CanvasAnh.veAnh28(cv, du.anh_dung_lai[c]);
      const cap = document.createElement('figcaption');
      const ten = document.createElement('strong');
      ten.textContent = 'Chữ số ' + c;
      const sai = document.createElement('span');
      sai.className = 'sai-so';
      sai.textContent = (pca ? 'Khoảng cách: ' : 'Sai số: ') + du.sai_so[c].toFixed(2);
      cap.appendChild(ten);
      cap.appendChild(sai);
      if (c === du.du_doan) {
        const nhan = document.createElement('span');
        nhan.className = 'nhan-du-doan';
        nhan.textContent = '★ Dự đoán';
        cap.appendChild(nhan);
      }
      fig.appendChild(cv);
      fig.appendChild(cap);
      hang.appendChild(fig);
    }
    CanvasAnh.veAnh28($('anh-vao'), du.anh_vao);
    const thuTu = du.sai_so.map(function (v, i) { return [v, i]; }).sort(function (a, b) { return a[0] - b[0]; });
    $('ket-luan-du-doan').textContent = 'Dự đoán: chữ số ' + thuTu[0][1] + ' (' + (pca ? 'khoảng cách' : 'sai số') +
      ' nhỏ nhất ' + thuTu[0][0].toFixed(2) + '). Gần nhất tiếp theo: chữ số ' + thuTu[1][1] + ' (' + thuTu[1][0].toFixed(2) +
      ', chênh ' + (thuTu[1][0] - thuTu[0][0]).toFixed(2) + '). Thời gian suy luận: ' + du.thoi_gian_ms.toFixed(1) + ' ms.';
    const khung = $('khung-pca-chung');
    khung.hidden = !(pca && du.anh_pca_chung);
    if (!khung.hidden) CanvasAnh.veAnh28($('anh-pca-chung'), du.anh_pca_chung);
  }

  async function capNhatDungLai() {
    if (!m6.anh) {
      $('hang-dung-lai').textContent = '';
      $('ket-luan-du-doan').textContent = 'Hãy vẽ một chữ số vào ô bên trên, hoặc bấm “Lấy ảnh”.';
      $('tt-dung-lai').className = 'trang-thai';
      $('tt-dung-lai').textContent = '';
      return;
    }
    const mang = mangKHienTai();
    const than = { anh: m6.anh, che_do: m6.cheDo, can_giua: m6.canGiua };
    if (dungKRieng()) than.k_rieng = mang; else than.k = m6.k;
    const id = ++m6.dem;
    try {
      const du = await goiApi('/api/dung_lai', $('tt-dung-lai'), capNhatDungLai, guiJson(than));
      if (id === m6.dem) veHang(du);   // bỏ qua kết quả của yêu cầu cũ đến muộn
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  function docOVe() {
    m6.anh = CanvasAnh.layAnh28($('o-ve'));
    m6.canGiua = true;
  }

  async function layAnhKiemTra() {
    const c = $('chon-chu-so').value;
    try {
      const du = await goiApi('/api/anh_kiem_tra?chu_so=' + c + '&hat=' + Math.floor(Math.random() * 1e9),
                              $('tt-dung-lai'), layAnhKiemTra);
      CanvasAnh.veLenOVe($('o-ve'), du.anh);
      m6.anh = du.anh;          // ảnh thật đã căn giữa sẵn nên không căn lại
      m6.canGiua = false;
      capNhatDungLai();
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function taiVec() {
    const c = $('chon-vec').value;
    const hang = $('hang-vec');
    try {
      const du = await goiApi('/api/vec_ky_di?chu_so=' + c + '&so_luong=6', $('tt-vec'), taiVec);
      hang.textContent = '';
      du.v.forEach(function (v, i) {
        const fig = document.createElement('figure');
        const cv = document.createElement('canvas');
        cv.setAttribute('role', 'img');
        cv.setAttribute('aria-label', 'Véc-tơ kỳ dị thứ ' + (i + 1) + ' của chữ số ' + c);
        CanvasAnh.veVecTo(cv, v);
        const cap = document.createElement('figcaption');
        cap.textContent = 'Véc-tơ ' + (i + 1) + ' (σ = ' + du.gia_tri_ky_di[i].toFixed(1) + ')';
        fig.appendChild(cv);
        fig.appendChild(cap);
        hang.appendChild(fig);
      });
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function taiPho() {
    try {
      const du = await goiApi('/api/pho_ky_di', $('tt-pho'), taiPho);
      BieuDo.veBieuDoPho($('bieu-do-pho'), du.gia_tri_ky_di, m6.k);
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  function veKetQuaDoChinhXac(d) {
    const ra = $('kq-do-chinh-xac');
    ra.textContent = '';
    const p = document.createElement('p');
    p.textContent = 'Độ chính xác trên tập ' + d.tap + ' (' + dinhDang(d.so_anh) + ' ảnh): ' + phanTram(d.acc) +
      ' với ' + dinhDang(d.so_tham_so) + ' tham số. Mốc k chung = ' + d.k_tham_chieu + ': ' + phanTram(d.acc_tham_chieu) +
      ' với ' + dinhDang(d.so_tham_so_tham_chieu) + ' tham số.';
    ra.appendChild(p);
    const cuon = document.createElement('div');
    cuon.className = 'cuon-ngang';
    const bang = document.createElement('table');
    bang.className = 'bang';
    const thead = document.createElement('thead');
    const hd = document.createElement('tr');
    ['Chữ số', 'k', 'Độ chính xác (%)', 'Mốc k = ' + d.k_tham_chieu + ' (%)', 'Chênh (điểm %)'].forEach(function (t) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = t;
      hd.appendChild(th);
    });
    thead.appendChild(hd);
    bang.appendChild(thead);
    const tbody = document.createElement('tbody');
    for (let c = 0; c < 10; c++) {
      const tr = document.createElement('tr');
      const chenh = (d.acc_tung_chu_so[c] - d.acc_tung_chu_so_tham_chieu[c]) * 100;
      [c, d.k[c], (d.acc_tung_chu_so[c] * 100).toFixed(2), (d.acc_tung_chu_so_tham_chieu[c] * 100).toFixed(2),
       (chenh >= 0 ? '+' : '') + chenh.toFixed(2)].forEach(function (o) {
        const td = document.createElement('td');
        td.textContent = o;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    }
    bang.appendChild(tbody);
    cuon.appendChild(bang);
    ra.appendChild(cuon);
  }

  async function tinhDoChinhXac() {
    try {
      const d = await goiApi('/api/do_chinh_xac', $('tt-do-chinh-xac'), tinhDoChinhXac, guiJson({ k_rieng: mangKHienTai() }));
      veKetQuaDoChinhXac(d);
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function dienKNangLuong() {
    try {
      const d = await goiApi('/api/k_rieng', $('tt-do-chinh-xac'), dienKNangLuong);
      document.querySelectorAll('#o-k-rieng input').forEach(function (i, c) { i.value = d.k[c]; });
      $('dung-k-rieng').checked = true;
      capNhatDungLai();
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  khoiTao.man6 = function () {
    // danh sách chữ số, ô k riêng
    ['chon-chu-so', 'chon-vec'].forEach(function (id) {
      for (let c = 0; c < 10; c++) {
        const o = document.createElement('option');
        o.value = c;
        o.textContent = c;
        $(id).appendChild(o);
      }
    });
    $('chon-chu-so').value = '4';     // cặp 4 và 9 hay bị lẫn: ví dụ mở đầu
    $('chon-vec').value = '1';
    const luoiK = $('o-k-rieng');
    for (let c = 0; c < 10; c++) {
      const nhan = document.createElement('label');
      nhan.textContent = 'Chữ số ' + c;
      const o = document.createElement('input');
      o.type = 'number';
      o.min = 1;
      o.max = 80;
      o.value = m6.k;
      o.addEventListener('input', function () { if (dungKRieng()) troChoi(capNhatDungLai, 200)(); });
      nhan.appendChild(o);
      luoiK.appendChild(nhan);
    }

    const veLai = troChoi(capNhatDungLai, 150);
    CanvasAnh.khoiTaoOVe($('o-ve'), {
      batDau: function () { /* ảnh đang được chỉnh sửa */ },
      dangVe: function () { docOVe(); veLai(); },
      ketThuc: function () { docOVe(); capNhatDungLai(); },
    });
    $('nut-xoa').addEventListener('click', function () {
      CanvasAnh.xoaOVe($('o-ve'));
      m6.anh = null;
      capNhatDungLai();
    });
    $('nut-anh-kiem-tra').addEventListener('click', layAnhKiemTra);
    $('chon-chu-so').addEventListener('change', layAnhKiemTra);

    $('thanh-k').addEventListener('input', function () {
      m6.k = kHopLe(this.value);
      $('gia-tri-k').textContent = m6.k;
      if (!dungKRieng()) document.querySelectorAll('#o-k-rieng input').forEach(function (i) { i.value = m6.k; });
      BieuDo.capNhatVachK($('bieu-do-pho'), m6.k);
      veLai();
    });
    document.querySelectorAll('input[name="che-do"]').forEach(function (r) {
      r.addEventListener('change', function () { m6.cheDo = this.value; capNhatDungLai(); });
    });
    $('dung-k-rieng').addEventListener('change', capNhatDungLai);
    $('nut-k-nang-luong').addEventListener('click', dienKNangLuong);
    $('nut-do-chinh-xac').addEventListener('click', tinhDoChinhXac);
    $('chon-vec').addEventListener('change', taiVec);

    taiPho();
    taiVec();
    layAnhKiemTra();   // mở đầu bằng một ảnh thật của chữ số 4
  };



  // =====================================================================
  // Màn hình 2: thử mô hình trực tiếp
  // =====================================================================
  const m2 = { anh: null, nhan: null, dem: 0 };

  // Đọc văn bản chứa 784 số (hoặc 785 số: nhãn + 784 điểm ảnh, như train.csv của Kaggle)
  function docDongDuLieu(van) {
    const so = van.split(/[\s,;]+/).filter(function (t) { return t !== ''; }).map(Number);
    if (so.some(function (v) { return isNaN(v); })) throw new Error('Có giá trị không phải số. Chỉ dùng các số cách nhau bằng dấu phẩy hoặc khoảng trắng.');
    let nhan = null, anh = so;
    if (so.length === 785) { nhan = so[0]; anh = so.slice(1); }
    if (anh.length !== 784) throw new Error('Cần đúng 784 giá trị điểm ảnh (hoặc 785 nếu số đầu là nhãn), nhưng nhận được ' + so.length + '.');
    if (nhan !== null && (!Number.isInteger(nhan) || nhan < 0 || nhan > 9)) throw new Error('Nhãn (số đầu tiên) phải là số nguyên từ 0 đến 9.');
    const lon = Math.max.apply(null, anh), be = Math.min.apply(null, anh);
    if (be < 0 || lon > 255) throw new Error('Giá trị điểm ảnh phải nằm trong khoảng 0 đến 255.');
    if (lon <= 1) anh = anh.map(function (v) { return Math.round(v * 255); });   // dữ liệu đã chia 255
    return { anh: anh, nhan: nhan };
  }

  function chonMo(nhan) { return Array.from(document.querySelectorAll('input[name="mo-hinh2"]:checked')).map(function (c) { return c.value; }); }

  function veKetQua2(r, nhanThat) {
    const the = document.createElement('article');
    the.className = 'the-kq';
    const ten = document.createElement('h4');
    ten.textContent = r.ten;
    const nhom = document.createElement('p');
    nhom.className = 'nhom';
    nhom.textContent = r.nhom;
    const lon = document.createElement('p');
    lon.className = 'lon';
    lon.textContent = 'Dự đoán: ' + r.du_doan;
    const tin = document.createElement('p');
    tin.textContent = 'Độ tin cậy: ' + phanTram(r.do_tin_cay) + ' · Thời gian: ' + r.thoi_gian_ms.toFixed(1) + ' ms';
    the.appendChild(ten);
    the.appendChild(nhom);
    the.appendChild(lon);
    the.appendChild(tin);
    if (nhanThat !== null) {
      const dung = r.du_doan === nhanThat;
      const kq = document.createElement('p');
      kq.className = dung ? 'dung' : 'sai';
      kq.textContent = dung ? '✓ Đúng (nhãn thật ' + nhanThat + ')' : '✗ Sai (nhãn thật ' + nhanThat + ')';
      the.appendChild(kq);
    }
    r.xac_suat.forEach(function (p, c) {
      const hang = document.createElement('div');
      hang.className = 'xs-hang' + (c === r.du_doan ? ' cao-nhat' : '');
      const nhanC = document.createElement('span');
      nhanC.textContent = (c === r.du_doan ? '★ ' : '') + 'Số ' + c;
      const nen = document.createElement('div');
      nen.className = 'xs-nen';
      const thanh = document.createElement('div');
      thanh.className = 'xs-thanh';
      thanh.style.width = (p * 100).toFixed(1) + '%';
      nen.appendChild(thanh);
      const so = document.createElement('span');
      so.className = 'so';
      so.textContent = phanTram(p);
      hang.appendChild(nhanC);
      hang.appendChild(nen);
      hang.appendChild(so);
      the.appendChild(hang);
    });
    const gc = document.createElement('p');
    gc.className = 'ghi-chu';
    gc.textContent = r.ghi_chu;
    the.appendChild(gc);
    return the;
  }

  async function duDoan2() {
    const luoi = $('luoi-ket-qua');
    if (!m2.anh) {
      hienTrangThai($('tt-du-doan'), 'dang-tai', 'Chưa có mẫu. Hãy chọn hoặc nhập một mẫu ở bước 1.');
      return;
    }
    const mo = chonMo();
    if (mo.length === 0) {
      hienTrangThai($('tt-du-doan'), 'loi', 'Hãy chọn ít nhất một mô hình.');
      return;
    }
    const id = ++m2.dem;
    try {
      const du = await goiApi('/api/du_doan', $('tt-du-doan'), duDoan2,
        guiJson({ anh: m2.anh, mo_hinh: mo, k: kHopLe($('k-man2').value), can_giua: false }));
      if (id !== m2.dem) return;
      luoi.textContent = '';
      du.ket_qua.forEach(function (r) { luoi.appendChild(veKetQua2(r, m2.nhan)); });
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  function datMau2(anh, nhan, mota) {
    m2.anh = anh;
    m2.nhan = nhan;
    CanvasAnh.veAnh28($('cv-mau2'), anh);
    $('cap-mau2').textContent = mota + (nhan !== null ? ', nhãn thật: ' + nhan : ', chưa biết nhãn thật');
    duDoan2();
  }

  async function layAnh2(url, mota) {
    try {
      const du = await goiApi(url, $('tt-mau2'), function () { layAnh2(url, mota); });
      datMau2(du.anh, du.nhan, mota + ' (chỉ số ' + du.chi_so + ')');
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  function dungDuLieuTho(van) {
    try {
      const d = docDongDuLieu(van);
      hienTrangThai($('tt-mau2'), 'thanh-cong', '✓ Đọc được 784 giá trị điểm ảnh' + (d.nhan !== null ? ' và nhãn ' + d.nhan : ''));
      datMau2(d.anh, d.nhan, 'Mẫu do bạn cung cấp');
    } catch (loi) {
      hienTrangThai($('tt-mau2'), 'loi', loi.message);
    }
  }

  khoiTao.man2 = function () {
    const sel = $('chon-chu-so2');
    for (let c = 0; c < 10; c++) {
      const o = document.createElement('option');
      o.value = c;
      o.textContent = c;
      sel.appendChild(o);
    }
    sel.value = '4';
    const hienKhoi = function () {
      const nguon = document.querySelector('input[name="nguon-mau"]:checked').value;
      $('khoi-kiem-tra').hidden = nguon !== 'kiem-tra';
      $('khoi-nhap').hidden = nguon !== 'nhap';
      $('khoi-tai-len').hidden = nguon !== 'tai-len';
    };
    document.querySelectorAll('input[name="nguon-mau"]').forEach(function (r) { r.addEventListener('change', hienKhoi); });
    $('nut-anh-ngau-nhien').addEventListener('click', function () {
      layAnh2('/api/anh_kiem_tra?chu_so=' + sel.value + '&hat=' + Math.floor(Math.random() * 1e9), 'Ảnh kiểm tra');
    });
    sel.addEventListener('change', function () { $('nut-anh-ngau-nhien').click(); });
    $('nut-theo-chi-so').addEventListener('click', function () {
      const i = Math.max(0, Math.min(9999, parseInt($('chi-so-kt').value, 10) || 0));
      layAnh2('/api/anh_kiem_tra_theo_chi_so?chi_so=' + i, 'Ảnh kiểm tra');
    });
    $('nut-dung-gia-tri').addEventListener('click', function () { dungDuLieuTho($('nhap-gia-tri').value); });
    $('tai-len-tep').addEventListener('change', function () {
      const tep = this.files[0];
      if (!tep) return;
      const doc = new FileReader();
      doc.onload = function () {
        // lấy dòng đầu tiên đọc được; bỏ qua dòng tiêu đề kiểu "label,pixel0,pixel1,..."
        const dong = String(doc.result).split(/\r?\n/);
        for (let i = 0; i < dong.length; i++) {
          try { docDongDuLieu(dong[i]); dungDuLieuTho(dong[i]); return; } catch (e) { /* thử dòng kế tiếp */ }
        }
        hienTrangThai($('tt-mau2'), 'loi', 'Không tìm thấy dòng nào có 784 (hoặc 785) giá trị hợp lệ trong tệp này.');
      };
      doc.onerror = function () { hienTrangThai($('tt-mau2'), 'loi', 'Không đọc được tệp.'); };
      doc.readAsText(tep);
    });
    $('nut-du-doan').addEventListener('click', duDoan2);
    document.querySelectorAll('input[name="mo-hinh2"]').forEach(function (c) { c.addEventListener('change', duDoan2); });
    $('k-man2').addEventListener('change', duDoan2);
    $('nut-anh-ngau-nhien').click();   // mở đầu bằng một ảnh thật của chữ số 4
  };

  // =====================================================================
  // Màn hình 3: huấn luyện chạy nền, hỏi trạng thái định kỳ
  // =====================================================================
  const m3 = { hen: null };

  function dangChay3(chay) {
    $('nut-chay').disabled = chay;
    $('nut-dung').disabled = !chay;
    document.querySelectorAll('#form-huan-luyen input, #form-huan-luyen select').forEach(function (e) { e.disabled = chay; });
  }

  function veKetQua3(kq) {
    $('khung-ket-qua3').hidden = false;
    $('tom-tat3').textContent = 'Độ chính xác trên tập kiểm định: ' + phanTram(kq.acc_tb) + ' ± ' + (kq.acc_sd * 100).toFixed(2).replace('.', ',') +
      '% (' + kq.so_lan + ' lần chạy, ' + dinhDang(kq.so_anh_kiem_dinh) + ' ảnh mỗi lần) · huấn luyện ' + kq.t_huan_luyen_s_tb.toFixed(2) +
      ' s · dự đoán ' + kq.ms_moi_mau_tb.toFixed(4) + ' ms/mẫu' + (kq.k_dung ? ' · k thực dùng = ' + kq.k_dung : '') +
      ' · ' + dinhDang(kq.so_mau) + ' ảnh huấn luyện.';
    BieuDo.veMaTranNhamLan($('bieu-do-nham-lan'), kq.ma_tran_nham_lan);
    const tbody = document.querySelector('#bang-prf tbody');
    tbody.textContent = '';
    kq.theo_lop.forEach(function (r) {
      const tr = document.createElement('tr');
      [r.chu_so, (r.precision * 100).toFixed(2), (r.recall * 100).toFixed(2), (r.f1 * 100).toFixed(2), dinhDang(r.so_mau)].forEach(function (o) {
        const td = document.createElement('td');
        td.textContent = o;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    const tb = function (k) { return kq.theo_lop.reduce(function (a, r) { return a + r[k]; }, 0) / 10; };
    const tr = document.createElement('tr');
    ['Trung bình', (tb('precision') * 100).toFixed(2), (tb('recall') * 100).toFixed(2), (tb('f1') * 100).toFixed(2), dinhDang(kq.theo_lop.reduce(function (a, r) { return a + r.so_mau; }, 0))].forEach(function (o) {
      const td = document.createElement('th');
      td.scope = 'row';
      td.textContent = o;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }

  function capNhat3(d) {
    const phan = Math.round(d.tien_do * 100);
    $('thanh-tien-do').value = phan;
    $('chu-tien-do').textContent = phan + '%';
    $('buoc-hien-tai').textContent = '· ' + d.buoc;
    const nk = $('nhat-ky');
    nk.textContent = d.nhat_ky.length ? d.nhat_ky.join('\n') : 'Chưa chạy.';
    nk.scrollTop = nk.scrollHeight;
    if (d.trang_thai === 'dang_chay') {
      dangChay3(true);
      if (!m3.hen) m3.hen = setInterval(hoiTrangThai3, 400);   // khôi phục việc đang chạy khi đổi tab hoặc tải lại trang
      hienTrangThai($('tt-huan-luyen'), 'dang-tai', 'Đang chạy… ' + d.thoi_gian_s.toFixed(1) + ' s');
    } else {
      dangChay3(false);
      clearInterval(m3.hen);
      m3.hen = null;
      if (d.trang_thai === 'xong') {
        hienTrangThai($('tt-huan-luyen'), 'thanh-cong', '✓ Hoàn tất sau ' + d.thoi_gian_s.toFixed(1) + ' s');
        veKetQua3(d.ket_qua);
      } else if (d.trang_thai === 'da_dung') {
        hienTrangThai($('tt-huan-luyen'), 'dang-tai', 'Đã dừng sau ' + d.thoi_gian_s.toFixed(1) + ' s, không có kết quả.');
      } else if (d.trang_thai === 'loi') {
        hienTrangThai($('tt-huan-luyen'), 'loi', d.buoc);
      }
    }
  }

  async function hoiTrangThai3() {
    try {
      const res = await fetch('/api/train/status');
      if (!res.ok) throw new Error('Máy chủ trả về lỗi ' + res.status);
      capNhat3(await res.json());
    } catch (loi) {
      clearInterval(m3.hen);
      m3.hen = null;
      dangChay3(false);
      hienTrangThai($('tt-huan-luyen'), 'loi',
        (loi && loi.name === 'TypeError' ? 'Mất kết nối với máy chủ khi hỏi tiến độ.' : loi.message), hoiLai3);
    }
  }

  function hoiLai3() {
    if (m3.hen) clearInterval(m3.hen);
    m3.hen = setInterval(hoiTrangThai3, 400);   // hỏi định kỳ 300-1000 ms, đúng khuyến nghị của đề
    hoiTrangThai3();
  }

  async function chayHuanLuyen() {
    $('khung-ket-qua3').hidden = true;
    const than = {
      mo_hinh: $('ht-mo-hinh').value, k: kHopLe($('ht-k').value),
      so_mau: Math.max(100, Math.min(5000, parseInt($('ht-so-mau').value, 10) || 3000)),
      so_lan: Math.max(1, Math.min(5, parseInt($('ht-so-lan').value, 10) || 3)),
      hat_giong: Math.max(0, parseInt($('ht-hat-giong').value, 10) || 0),
    };
    try {
      await goiApi('/api/train', $('tt-huan-luyen'), chayHuanLuyen, guiJson(than));
      hoiLai3();
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  khoiTao.man3 = function () {
    $('nut-chay').addEventListener('click', chayHuanLuyen);
    $('nut-dung').addEventListener('click', async function () {
      try { await goiApi('/api/train/stop', $('tt-huan-luyen'), null, { method: 'POST' }); } catch (e) { /* đã hiện lỗi */ }
      hoiLai3();
    });
    hoiTrangThai3();   // khôi phục nếu đã có việc đang chạy hoặc vừa xong (đổi tab, tải lại trang)
  };

  // =====================================================================
  // Màn hình 5: so sánh và kết quả (đọc results/ đã tính sẵn)
  // =====================================================================
  const m5 = { du: null, khoa: 'acc_kiem_tra', sapXep: { id: 'acc_kiem_tra', huong: -1 } };
  const MO_HINH_QUET_K = ['svd_tung_lop', 'pca_chung_tam_lop'];
  const pc = function (x) { return (x.mean * 100).toFixed(2) + ' ± ' + (x.std * 100).toFixed(2); };
  const COT5 = [
    { id: 'ten', nhan: 'Mô hình', so: false, lay: function (r) { return r.ten; }, hien: function (r) { return r.ten; } },
    { id: 'cau_hinh', nhan: 'Cấu hình', so: false, lay: function (r) { return r.cau_hinh || '-'; }, hien: function (r) { return r.cau_hinh || '-'; } },
    { id: 'acc_kiem_dinh', nhan: 'Acc kiểm định (%)', so: true, lay: function (r) { return r.acc_kiem_dinh.mean; }, hien: function (r) { return pc(r.acc_kiem_dinh); } },
    { id: 'acc_kiem_tra', nhan: 'Acc kiểm tra (%)', so: true, lay: function (r) { return r.acc_kiem_tra.mean; }, hien: function (r) { return pc(r.acc_kiem_tra); } },
    { id: 't_huan_luyen_s', nhan: 'T huấn luyện (s)', so: true, lay: function (r) { return r.t_huan_luyen_s; }, hien: function (r) { return r.t_huan_luyen_s.toFixed(2); } },
    { id: 'ms_moi_mau', nhan: 'ms/mẫu', so: true, lay: function (r) { return r.ms_moi_mau; }, hien: function (r) { return r.ms_moi_mau.toFixed(4); } },
    { id: 'so_tham_so', nhan: 'Số tham số', so: true, lay: function (r) { return r.so_tham_so; }, hien: function (r) { return dinhDang(r.so_tham_so); } },
    { id: 'chinh', nhan: 'Chính', so: false, lay: function (r) { return chinh5(r) ? 1 : 0; }, hien: function (r) { return chinh5(r) ? '✓' : ''; } },
  ];
  function chinh5(r) { return r.chon_tren_kiem_dinh || MO_HINH_QUET_K.indexOf(r.mo_hinh) < 0; }

  function veBang5() {
    const tr = $('hang-tieu-de5');
    tr.textContent = '';
    COT5.forEach(function (c) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.setAttribute('aria-sort', m5.sapXep.id === c.id ? (m5.sapXep.huong > 0 ? 'ascending' : 'descending') : 'none');
      const nut = document.createElement('button');
      nut.type = 'button';
      nut.textContent = c.nhan + (m5.sapXep.id === c.id ? (m5.sapXep.huong > 0 ? ' ▲' : ' ▼') : '');
      nut.addEventListener('click', function () {
        m5.sapXep = { id: c.id, huong: m5.sapXep.id === c.id ? -m5.sapXep.huong : (c.so ? -1 : 1) };
        veBang5();
      });
      th.appendChild(nut);
      tr.appendChild(th);
    });
    const cot = COT5.filter(function (c) { return c.id === m5.sapXep.id; })[0];
    const hang = m5.du.bang.slice().sort(function (a, b) {
      const x = cot.lay(a), y = cot.lay(b);
      return (x < y ? -1 : x > y ? 1 : 0) * m5.sapXep.huong;
    });
    const tbody = document.querySelector('#bang-ket-qua tbody');
    tbody.textContent = '';
    hang.forEach(function (r) {
      const t = document.createElement('tr');
      if (chinh5(r)) t.className = 'chinh';
      COT5.forEach(function (c, i) {
        const o = document.createElement(i === 0 ? 'th' : 'td');
        if (i === 0) o.scope = 'row';
        if (c.so) o.className = 'so';
        o.textContent = c.hien(r);
        t.appendChild(o);
      });
      tbody.appendChild(t);
    });
  }

  function veBieuDo5() {
    const hangChinh = m5.du.bang.filter(chinh5).sort(function (a, b) { return b[m5.khoa].mean - a[m5.khoa].mean; });
    BieuDo.veBieuDoCot($('bieu-do-cot'), hangChinh, m5.khoa);
    const bl = ['doan_lop_dong_nhat', 'truncatedsvd_logreg', 'knn_784'].map(function (id) {
      const r = m5.du.bang.filter(function (x) { return x.mo_hinh === id; })[0];
      return r ? { ten: r.ten, y: r[m5.khoa].mean } : null;
    }).filter(Boolean);
    BieuDo.veBieuDoDuongK($('bieu-do-duong-k'), m5.du.duong_cong, bl, m5.khoa === 'acc_kiem_tra' ? 'kiem_tra' : 'kiem_dinh', null);
  }

  async function taiMan5() {
    try {
      m5.du = await goiApi('/api/results', $('tt-man5'), taiMan5);
      $('chu-thich-man5').textContent = 'Số liệu đọc từ results/ đã tính sẵn, không tính lại: trung bình ± độ lệch chuẩn của ' +
        m5.du.so_lan_chay + ' lần chạy (hạt giống khác nhau). Cấu hình được chọn trên tập kiểm định; báo cáo cuối là tập kiểm tra.';
      veBang5();
      veBieuDo5();
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  khoiTao.man5 = function () {
    document.querySelectorAll('input[name="tap5"]').forEach(function (r) {
      r.addEventListener('change', function () { m5.khoa = this.value; if (m5.du) veBieuDo5(); });
    });
    taiMan5();
  };

  // =====================================================================
  // Màn hình 4: phân tích giảm chiều
  // =====================================================================
  const m4 = { k: 20, anh: null, nhan: null, kq: null, hn: null, dem: 0 };

  function taoOption(sel, gia_tri, nhan) {
    const o = document.createElement('option');
    o.value = gia_tri;
    o.textContent = nhan === undefined ? gia_tri : nhan;
    sel.appendChild(o);
  }

  function datTruc(k) {
    [['chon-truc-x', 1], ['chon-truc-y', 2]].forEach(function (t) {
      const sel = $(t[0]);
      const cu = parseInt(sel.value, 10) || t[1];
      sel.textContent = '';
      for (let i = 1; i <= k; i++) taoOption(sel, i);
      sel.value = String(Math.min(cu, k));
    });
  }

  function veDocSo4(pn, hn) {
    const nl = pn.giu_lop ? pn.giu_lop.reduce(function (a, b) { return a + b; }, 0) / 10 : null;
    const muc = [
      ['Phương sai PCA chung giữ lại', phanTram(pn.giu_pca)],
      ['Năng lượng giữ lại, trung bình 10 chữ số', nl === null ? 'chưa có results/pho_ky_di.csv' : phanTram(nl)],
      ['Tỉ số nén (784 / k)', pn.ti_so_nen.toFixed(1) + ' : 1'],
      ['Độ chính xác SVD từng lớp (kiểm định)', hn ? phanTram(hn.svd_tung_lop) : '…'],
      ['Độ chính xác PCA chung + tâm lớp (kiểm định)', hn ? phanTram(hn.pca_chung_tam_lop) : '…'],
      ['Số tham số SVD từng lớp / PCA chung', dinhDang(m4.k * 7840) + ' / ' + dinhDang(m4.k * 794 + 784)],
    ];
    const dl = $('doc-so4');
    dl.textContent = '';
    muc.forEach(function (m) {
      const d = document.createElement('div');
      const dt = document.createElement('dt');
      dt.textContent = m[0];
      const dd = document.createElement('dd');
      dd.textContent = m[1];
      d.appendChild(dt);
      d.appendChild(dd);
      dl.appendChild(d);
    });
  }

  async function taiPhanTan() {
    try {
      const du = await goiApi('/api/pca?truc_x=' + $('chon-truc-x').value + '&truc_y=' + $('chon-truc-y').value, $('tt-phan-tan'), taiPhanTan);
      BieuDo.veBieuDoPhanTan($('bieu-do-phan-tan'), du);
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  function veHieuNang4() {
    if (!m4.kq) return;
    const bl = m4.kq.bang.filter(function (r) { return r.mo_hinh === 'knn_784' || r.mo_hinh === 'truncatedsvd_logreg'; })
      .map(function (r) { return { ten: r.ten, y: r.acc_kiem_dinh.mean }; });
    BieuDo.veBieuDoDuongK($('bieu-do-hieu-nang'), m4.kq.duong_cong, bl, 'kiem_dinh',
      m4.hn ? { k: m4.k, svd: m4.hn.svd_tung_lop, pca: m4.hn.pca_chung_tam_lop } : null);
  }

  async function dungLai4() {
    if (!m4.anh) return;
    const id = m4.dem;
    try {
      const a = await goiApi('/api/dung_lai', $('tt-dung-lai4'), dungLai4, guiJson({ anh: m4.anh, che_do: 'svd_tung_lop', k: m4.k, can_giua: false }));
      const b = await goiApi('/api/dung_lai', $('tt-dung-lai4'), dungLai4, guiJson({ anh: m4.anh, che_do: 'pca_chung', k: m4.k, can_giua: false }));
      if (id !== m4.dem) return;
      CanvasAnh.veAnh28($('cv-goc4'), m4.anh);
      CanvasAnh.veAnh28($('cv-svd4'), a.anh_dung_lai[m4.nhan]);
      CanvasAnh.veAnh28($('cv-pca4'), b.anh_pca_chung);
      $('cap-svd4').textContent = 'SVD của chữ số ' + m4.nhan + ', k = ' + m4.k + ' (sai số ' + a.sai_so[m4.nhan].toFixed(2) + ')';
      $('cap-pca4').textContent = 'PCA chung, k = ' + m4.k + ' (sai số ' + b.sai_so_pca_chung.toFixed(2) + ')';
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function taiAnh4() {
    try {
      const du = await goiApi('/api/anh_kiem_tra?chu_so=' + $('chon-chu-so4').value + '&hat=' + Math.floor(Math.random() * 1e9),
                              $('tt-dung-lai4'), taiAnh4);
      m4.anh = du.anh;
      m4.nhan = du.nhan;
      dungLai4();
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function taiThanhPhan() {
    const nguon = $('chon-nguon').value;
    const chiSo = Math.max(1, Math.min(m4.k, parseInt($('chon-thanh-phan').value, 10) || 1));
    try {
      const du = await goiApi('/api/thanh_phan?nguon=' + nguon + '&chi_so=' + chiSo + '&top=10', $('tt-thanh-phan'), taiThanhPhan);
      CanvasAnh.veVecTo($('cv-thanh-phan'), du.v);
      $('cap-trong-so').textContent = (nguon === 'pca' ? 'Thành phần chính ' + chiSo + ' của PCA chung (' + phanTram(du.ty_le_phuong_sai) + ' phương sai)'
        : 'Véc-tơ kỳ dị ' + chiSo + ' của chữ số ' + nguon) + ': mười điểm ảnh gốc có trọng số lớn nhất';
      const tbody = document.querySelector('#bang-trong-so tbody');
      tbody.textContent = '';
      du.top.forEach(function (t) {
        const tr = document.createElement('tr');
        [t.diem_anh, t.hang, t.cot, t.trong_so.toFixed(4)].forEach(function (o) {
          const td = document.createElement('td');
          td.textContent = o;
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
  }

  async function capNhat4() {
    const k = m4.k;
    $('chon-thanh-phan').max = k;
    if (parseInt($('chon-thanh-phan').value, 10) > k) $('chon-thanh-phan').value = k;
    const truocX = $('chon-truc-x').value, truocY = $('chon-truc-y').value;
    datTruc(k);
    const doiTruc = truocX !== $('chon-truc-x').value || truocY !== $('chon-truc-y').value;
    m4.dem++;
    m4.hn = null;
    try {
      const pn = await goiApi('/api/phuong_sai?k=' + k, $('tt-tich-luy'), capNhat4);
      pn.k = k;
      veDocSo4(pn, null);
      BieuDo.veBieuDoTichLuy($('bieu-do-tich-luy'), pn);
      const hn = await goiApi('/api/hieu_nang?k=' + k, $('tt-hieu-nang'), capNhat4);
      if (k !== m4.k) return;   // người dùng đã kéo sang k khác
      m4.hn = hn;
      veDocSo4(pn, hn);
      veHieuNang4();
    } catch (e) { /* trạng thái lỗi đã hiện trong trang */ }
    dungLai4();
    taiThanhPhan();
    if (doiTruc) taiPhanTan();
  }

  khoiTao.man4 = async function () {
    for (let c = 0; c < 10; c++) taoOption($('chon-chu-so4'), c);
    $('chon-chu-so4').value = '4';
    taoOption($('chon-nguon'), 'pca', 'PCA chung');
    for (let c = 0; c < 10; c++) taoOption($('chon-nguon'), c, 'SVD của chữ số ' + c);
    datTruc(m4.k);
    const veLai = troChoi(capNhat4, 250);
    $('thanh-k4').addEventListener('input', function () {
      m4.k = kHopLe(this.value);
      $('gia-tri-k4').textContent = m4.k;
      veLai();
    });
    $('chon-truc-x').addEventListener('change', taiPhanTan);
    $('chon-truc-y').addEventListener('change', taiPhanTan);
    $('nut-anh4').addEventListener('click', taiAnh4);
    $('chon-chu-so4').addEventListener('change', taiAnh4);
    $('chon-nguon').addEventListener('change', taiThanhPhan);
    $('chon-thanh-phan').addEventListener('change', taiThanhPhan);
    try {
      m4.kq = await goiApi('/api/results', $('tt-hieu-nang'), khoiTao.man4);
    } catch (e) { /* vẫn dùng được các phần còn lại */ }
    taiPhanTan();
    taiAnh4();
    capNhat4();
  };

  window.addEventListener('hashchange', hienManHinh);
  window.addEventListener('DOMContentLoaded', hienManHinh);
})();
