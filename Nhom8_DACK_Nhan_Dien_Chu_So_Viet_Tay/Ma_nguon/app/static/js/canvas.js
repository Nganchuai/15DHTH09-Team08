/* Vẽ và đọc ảnh bằng HTML5 Canvas, không dùng thư viện. */
(function () {
  'use strict';

  const CO = 280;   // ô vẽ 280x280 px = lưới 28x28, mỗi điểm ảnh MNIST ứng với 10x10 px

  // mang: 784 số nguyên 0-255 (MNIST: nét chữ có giá trị cao). Hiển thị chữ đen trên nền trắng.
  function veAnh28(canvas, mang) {
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext('2d');
    const anh = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = 255 - mang[i];
      anh.data[4 * i] = v;
      anh.data[4 * i + 1] = v;
      anh.data[4 * i + 2] = v;
      anh.data[4 * i + 3] = 255;
    }
    ctx.putImageData(anh, 0, 0);
  }

  // Véc-tơ có dấu: đỏ = dương, xanh = âm, trắng = 0 (cường độ theo giá trị tuyệt đối lớn nhất)
  function veVecTo(canvas, mang) {
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext('2d');
    const anh = ctx.createImageData(28, 28);
    let lon = 0;
    for (let i = 0; i < 784; i++) lon = Math.max(lon, Math.abs(mang[i]));
    if (lon === 0) lon = 1;
    for (let i = 0; i < 784; i++) {
      const t = Math.round(255 * (1 - Math.abs(mang[i]) / lon));
      anh.data[4 * i] = mang[i] >= 0 ? 255 : t;
      anh.data[4 * i + 1] = t;
      anh.data[4 * i + 2] = mang[i] >= 0 ? t : 255;
      anh.data[4 * i + 3] = 255;
    }
    ctx.putImageData(anh, 0, 0);
  }

  function xoaOVe(canvas) {
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  // Đưa một ảnh 28x28 (mảng 784) lên ô vẽ lớn
  function veLenOVe(canvas, mang) {
    xoaOVe(canvas);
    const tam = document.createElement('canvas');
    veAnh28(tam, mang);
    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tam, 0, 0, canvas.width, canvas.height);
  }

  // Đọc ô vẽ -> mảng 784 số nguyên 0-255, theo cách chuẩn bị của MNIST:
  // cắt khung bao quanh nét chữ, thu phóng cho vừa khung 20x20 rồi đặt vào giữa ô 28x28.
  // Trả về null nếu ô còn trống.
  function layAnh28(canvas) {
    const w = canvas.width, h = canvas.height;
    const d = canvas.getContext('2d').getImageData(0, 0, w, h).data;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (255 - d[4 * (y * w + x)] > 40) {
          if (x < x0) x0 = x;
          if (x > x1) x1 = x;
          if (y < y0) y0 = y;
          if (y > y1) y1 = y;
        }
      }
    }
    if (x1 < 0) return null;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const ts = (w * 20 / 28) / Math.max(bw, bh);
    const dw = bw * ts, dh = bh * ts;
    const tam = document.createElement('canvas');
    tam.width = w;
    tam.height = h;
    const tc = tam.getContext('2d');
    tc.fillStyle = '#ffffff';
    tc.fillRect(0, 0, w, h);
    tc.imageSmoothingEnabled = true;
    tc.drawImage(canvas, x0, y0, bw, bh, (w - dw) / 2, (h - dh) / 2, dw, dh);
    const e = tc.getImageData(0, 0, w, h).data;
    const b = w / 28;
    const ra = new Array(784);
    for (let r = 0; r < 28; r++) {
      for (let c = 0; c < 28; c++) {
        let tong = 0;
        for (let y = 0; y < b; y++) {
          for (let x = 0; x < b; x++) tong += 255 - e[4 * ((r * b + y) * w + c * b + x)];
        }
        ra[r * 28 + c] = Math.round(tong / (b * b));
      }
    }
    return ra;
  }

  // Cho phép vẽ bằng chuột / bút / ngón tay (Pointer Events). cb: {batDau, dangVe, ketThuc}
  function khoiTaoOVe(canvas, cb) {
    const ctx = canvas.getContext('2d');
    xoaOVe(canvas);
    let dangVe = false, lanCuoi = 0;

    function toaDo(e) {
      const r = canvas.getBoundingClientRect();
      const rong = r.width || canvas.width, cao = r.height || canvas.height;
      return [(e.clientX - r.left) * canvas.width / rong, (e.clientY - r.top) * canvas.height / cao];
    }
    canvas.addEventListener('pointerdown', function (e) {
      dangVe = true;
      try { canvas.setPointerCapture(e.pointerId); } catch (loi) { /* không bắt buộc */ }
      cb.batDau();
      const p = toaDo(e);
      ctx.fillStyle = '#000000';
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 18;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.arc(p[0], p[1], 9, 0, 2 * Math.PI);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      e.preventDefault();
    });
    canvas.addEventListener('pointermove', function (e) {
      if (!dangVe) return;
      const p = toaDo(e);
      ctx.lineTo(p[0], p[1]);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(p[0], p[1]);
      const bay = Date.now();
      if (bay - lanCuoi > 150) { lanCuoi = bay; cb.dangVe(); }
    });
    ['pointerup', 'pointercancel'].forEach(function (ten) {
      canvas.addEventListener(ten, function () {
        if (dangVe) { dangVe = false; cb.ketThuc(); }
      });
    });
  }

  window.CanvasAnh = { veAnh28: veAnh28, veVecTo: veVecTo, xoaOVe: xoaOVe, veLenOVe: veLenOVe,
                       layAnh28: layAnh28, khoiTaoOVe: khoiTaoOVe };
})();
