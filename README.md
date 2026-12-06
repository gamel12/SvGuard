# SVGuard - Deteksi Barang Tertinggal (prototipe)

Aplikasi web yang mendeteksi barang tertinggal lewat kamera. Model AI (TensorFlow.js + COCO-SSD) berjalan langsung di browser, tanpa server.

## Fitur
- Deteksi objek real-time dari webcam
- Alert dan alarm saat barang diam melewati batas waktu, dengan tangkapan bukti otomatis
- Pengaturan sensitivitas, radius pemilik, whitelist barang, dan zona pantau
- Penghitung orang, grafik kepadatan, deteksi lonjakan kerumunan, dan analisis perilaku mencurigakan

## Menjalankan
Kamera hanya bisa diakses lewat `localhost` atau HTTPS.
```bash
python -m http.server 8000       # lalu buka http://localhost:8000
```
Atau aktifkan GitHub Pages pada repo ini untuk demo online.

## Status
Prototipe, masih dalam pengembangan.

**Demo online:** https://gamel12.github.io/SvGuard/
**Video demo (28 detik):** [screenshots/demo.mp4](screenshots/demo.mp4)

## Tampilan

Peringatan saat barang ditinggal pemiliknya:

![Alarm barang tertinggal](screenshots/alarm.png)

Bukti tangkapan otomatis (barang diberi kotak dan label, lengkap dengan waktu):

![Bukti tangkapan](screenshots/bukti.png)
