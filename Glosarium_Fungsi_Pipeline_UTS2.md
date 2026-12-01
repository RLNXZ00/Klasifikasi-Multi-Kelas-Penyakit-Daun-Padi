# Glosarium Lengkap Fungsi & API per Pipeline — Proyek UTS 2 Computer Vision

**Topik:** Klasifikasi Multi-Kelas Penyakit Daun Padi (`Bacterialblight`, `Blast`, `Brownspot`, `Tungro`)  
**Cakupan:** 4 Notebook Model (`01_LeNet5`, `02_VGG16`, `03_ResNet50`, `04_EfficientNetB0`) + 1 Notebook Evaluasi (`05_Evaluasi_Perbandingan_4_Model`)  

> **Keterangan Label Jenis:**
> - **`[Buatan]`** = Fungsi/kelas yang kita tulis sendiri (`def` / `class`) di dalam notebook.
> - **`[PyTorch]` / `[Torchvision]` / `[Sklearn]` / `[Python]`** = Fungsi/API inti dari library yang dipanggil di dalam pipeline.

---

## BAGIAN A — NOTEBOOK PELATIHAN 4 MODEL (`01` s.d. `04`)

### Pipeline 1A — Setup Lingkungan, Reproducibility, & Deteksi Multi-GPU (Cell 02)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `seed_everything(seed=42)` | `[Buatan]` | Mengunci angka acak pada Python (`random`), NumPy (`np.random`), dan PyTorch CPU/GPU (`torch.manual_seed`, `cuda.manual_seed_all`). **Tujuan:** memastikan pengacakan batch, augmentasi, dan inisialisasi bobot konsisten sehingga perbandingan `Exp01`, `Exp02`, dan `Exp03` adil dan bisa direproduksi ulang. |
| `torch.backends.cudnn.benchmark = True` | `[PyTorch]` | Mengaktifkan auto-tuner CUDA/cuDNN untuk mencari algoritma konvolusi tercepat di GPU T4. Sangat efektif karena ukuran citra input selalu tetap (`224×224`). |
| `torch.device(...)` & `torch.cuda.device_count()` | `[PyTorch]` | Mendeteksi otomatis apakah GPU CUDA tersedia dan menghitung jumlah GPU aktif. Jika `NUM_GPUS > 1` (Kaggle T4 ×2), flag `USE_MULTI_GPU` otomatis bernilai `True`. |
| `torch.cuda.get_device_properties(i)` | `[PyTorch]` | Membaca nama GPU (mis. *Tesla T4*) dan kapasitas VRAM (GB) tiap kartu grafis untuk log verifikasi hardware. |

---

### Pipeline 1B — Unduh & Ekstrak Dataset Bersih dari Google Drive (Cell 03)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `gdown.download(id, output)` | `[Python]` | Mengunduh arsip `Rice_Leaf_Clean_Split.zip` langsung dari Google Drive ke Kaggle menggunakan `GDRIVE_FILE_ID` tanpa perlu login Google. |
| `!unzip -q -o` | `[Shell]` | Mengekstrak file ZIP secara senyap (`-q`) dan menimpa file lama bila ada (`-o`) ke folder `dataset_clean/`. |
| `find_split_root(base_dir)` | `[Buatan]` | Mencari folder induk yang memiliki ketiga subfolder `train/`, `val/`, dan `test/` secara rekursif (`rglob`). **Tujuan:** mencegah error path meskipun file ZIP terbungkus satu folder ekstra saat diekstrak. |

---

### Pipeline 2 — Show Dataset: EDA, Bukti Data Cleaning, Galeri 4×4, & Profil RGB (Cell 05)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `json.loads(...)` | `[Python]` | Membaca file `cleaning_report.json` (bila ada di dalam ZIP) untuk mencetak bukti audit data cleaning lokal (5.932 citra mentah → buang 1.180 duplikat → 4.752 citra unik `300×300` RGB). |
| `Image.open(path)` | `[PIL]` | Membuka file gambar daun padi untuk ditampilkan di galeri visual 4 kelas × 4 contoh dan dibaca ukuran pikselnya (`im.size`). |
| `np.asarray(im, dtype=np.float32).mean(axis=(0, 1))` | `[NumPy]` | Menghitung rata-rata intensitas warna kanal **Red, Green, Blue (0–255)** sepanjang tinggi & lebar citra. Dipakai untuk EDA profil warna tiap penyakit (misalnya `Tungro` cenderung lebih terang/kekuningan). |

---

### Pipeline 3 — Split Dataset & Verifikasi Zero-Leakage (Cell 07)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `hashlib.md5(f.read()).hexdigest()` | `[Python]` | Menghasilkan kode "sidik jari" unik (hash MD5) dari isi byte setiap gambar. |
| `md5_sets["train"] & md5_sets["test"]` | `[Python]` | Operasi irisan himpunan (*set intersection*) antar split. Jika hasilnya `0`, terbukti **Zero Data Leakage** (tidak ada gambar latihan yang bocor ke data validasi/ujian). |
| `im.size != (300, 300) or im.mode != "RGB"` | `[PIL]` | Audit kepatuhan format: memastikan tidak ada lagi citra non-persegi (seperti `Tungro` sebelum *center crop*) maupun gambar berkanal transparan `RGBA` (4 kanal). |
| `axes[0].pie(...)` & `df_plot.plot(kind="bar", stacked=True)` | `[Matplotlib]` | Memvisualisasikan proporsi global `70% Train : 15% Val : 15% Test` serta distribusi jumlah citra tiap kelas penyakit. |

---

### Pipeline 4 — Preprocessing, Augmentasi Data, & DataLoader (Cell 09)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `transforms.Compose([...])` | `[Torchvision]` | Merangkai beberapa tahap transformasi citra secara berurutan menjadi satu pipeline otomatis (dibuat 3 versi: `basic_train_transform`, `aggressive_train_transform`, dan `eval_transform`). |
| `transforms.Resize((224, 224))` | `[Torchvision]` | Menyamakan resolusi input menjadi `224×224` piksel untuk keempat model agar perbandingan adil dan sesuai ukuran standar ImageNet. |
| `transforms.RandomHorizontalFlip` & `RandomVerticalFlip` | `[Torchvision]` | Membalik citra secara horizontal/vertikal dengan peluang 50%. Aman untuk foto daun karena daun padi tetap valid dari orientasi mana pun. |
| `transforms.RandomRotation(degrees)` | `[Torchvision]` | Memutar citra acak (±15° pada Basic, ±30° pada Aggressive) untuk meniru variasi sudut kamera petani di sawah. |
| `transforms.RandomResizedCrop(...)` | `[Torchvision]` | Memotong acak 72%–100% area citra lalu me-resize ke `224×224` (khusus `Exp 03`). Melatih model mengenali penyakit pada jarak foto dekat maupun jauh. |
| `transforms.RandomAffine(...)` | `[Torchvision]` | Menggeser posisi (*translate* 8%) dan memiringkan (*shear* 8°) gambar (khusus `Exp 03`). |
| `transforms.ColorJitter(..., hue=0.02)` | `[Torchvision]` | Mengubah kecerahan, kontras, & saturasi untuk meniru cuaca mendung/terik. **`hue` dibatasi ketat `<= 0.02`** agar warna kuning khas `Tungro` tidak berubah menjadi coklat seperti `Brownspot`. |
| `transforms.ToTensor()` | `[Torchvision]` | Mengubah citra PIL `[0..255]` format `(H, W, C)` menjadi tensor PyTorch `[0.0..1.0]` format `(C, H, W)`. |
| `transforms.Normalize(MEAN, STD)` | `[Torchvision]` | Standardisasi z-score `(x - mean) / std` memakai statistik RGB ImageNet (`[0.485, 0.456, 0.406]` & `[0.229, 0.224, 0.225]`) agar distribusi input cocok dengan bobot pretrained. |
| `transforms.RandomErasing(p=0.25, ...)` | `[Torchvision]` | Menutup sebagian kecil petak gambar secara acak (2%–12% luas) dengan noise pada `Exp 03`. Memaksa CNN tidak bergantung pada satu titik bercak saja (tahan oklusi daun/tangan). |
| `datasets.ImageFolder(root, transform)` | `[Torchvision]` | Membaca dataset gambar otomatis berdasarkan nama subfolder (`Bacterialblight=0`, `Blast=1`, `Brownspot=2`, `Tungro=3`). |
| `DataLoader(..., drop_last=True, pin_memory=True)` | `[PyTorch]` | Mengelompokkan gambar ke dalam mini-batch (`BATCH_SIZE=64`, otomatis 32/GPU di T4 ×2). `pin_memory=True` mempercepat transfer CPU→GPU; **`drop_last=True`** pada train mencegah batch terakhir bersisa 1 gambar yang memicu crash `BatchNorm` pada Multi-GPU. |
| `np.bincount(...)` → `class_weights` | `[NumPy/PyTorch]` | Menghitung bobot kelas terbalik terhadap jumlah sampel (*Inverse Frequency Weighting*): kelas yang lebih sedikit mendapat bobot penalti loss sedikit lebih besar agar model tidak bias ke kelas mayoritas. |
| `denorm(tensor)` | `[Buatan]` | Membalikkan proses `Normalize` (`arr * STD + MEAN`) dan menukar dimensi `(C,H,W)` → `(H,W,C)` agar tensor bisa ditampilkan kembali sebagai foto normal di Matplotlib. |

---

### Pipeline 5A — Load Model & Strategi Freeze/Unfreeze (Cell 11 — Khusus per Arsitektur)

| Nama Fungsi / Kelas | Jenis | Berlaku di | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :---: | :--- |
| `class AdaptedLeNet5(nn.Module)` | `[Buatan]` | `01_LeNet5` | Definisi arsitektur LeNet-5 klasik yang diadaptasi ke RGB `224×224` (`Conv2d(3→6)` → `AvgPool` → `Conv2d(6→16)` → `AvgPool` → `AdaptiveAvgPool2d(5,5)` → `Linear 400→120→84→4`). Parameter `use_bn_dropout=True` (dipakai di `Exp02/03`) menambahkan `BatchNorm2d` + `Dropout(0.35)`. |
| `nn.AdaptiveAvgPool2d((5, 5))` | `[PyTorch]` | `01_LeNet5` | Memampatkan peta fitur spasial ukuran berapapun tepat menjadi `5×5` agar input layer Fully Connected tetap `16×5×5 = 400` seperti LeNet-5 asli (1998). |
| `build_model_for_exp(exp_key)` | `[Buatan]` | `01`–`04` | Factory function pembuat model bersih di GPU: pada LeNet memilih versi klasik vs BN+Dropout; pada VGG16/ResNet-50/EfficientNet-B0 mengunduh bobot pretrained ImageNet lalu mengganti kepala klasifikasi (*classifier head*) menjadi `4` kelas (+ `Dropout(0.4)` pada ResNet-50 & EfficientNet-B0). |
| `get_gradcam_layer(model, exp_key)` | `[Buatan]` | `01`–`04` | Mengembalikan layer konvolusi terdalam sebagai target **Grad-CAM**: `model.last_conv` (LeNet), `model.features[28]` (VGG16), `model.layer4[-1]` (ResNet-50), `model.features[-1]` (EfficientNet-B0). |
| `set_freeze_exp01(m)` | `[Buatan]` | `02`–`04` | **Strategi Exp 01 (Feature Extraction):** Mengatur `requires_grad = False` pada seluruh *backbone* konvolusi dan hanya melatih *classifier head* (`LR=3e-4` VGG / `1e-3` ResNet & EffNet). |
| `set_unfreeze_exp02_stage2(m)` | `[Buatan]` | `02`–`04` | **Strategi Exp 02 Tahap 2 (Progressive Fine-Tuning):** Membuka hanya blok konvolusi atas (`features[24:]` VGG16, `layer3+layer4` ResNet-50, `features[5:]` EffNet) dengan **Differential LR** (backbone jauh lebih kecil dari head) agar fitur tingkat tinggi beradaptasi ke tekstur daun tanpa merusak filter dasar ImageNet. |
| `set_full_unfreeze_exp03(m)` | `[Buatan]` | `02`–`04` | **Strategi Exp 03 (Full Unfreeze + 3-Tier Differential LR):** Membuka **100% layer** dengan 3 tingkat kecepatan belajar: layer awal (*early*, tepi/warna) paling lambat < layer dalam (*deep*, bentuk lesi) sedang < kepala (*head*) paling cepat. |

---

### Pipeline 5B — Engine Pelatihan, Early Stopping, & Evaluasi Test (Cell 12)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `unwrap_model(m)` | `[Buatan]` | Melepas pembungkus `nn.DataParallel` (`m.module`) sebelum menyimpan/memuat `state_dict`. **Tujuan:** memastikan file bobot `.pth` tidak memiliki awalan key `module.` sehingga portabel dijalankan di 1 GPU atau CPU. |
| `wrap_multi_gpu(m)` | `[Buatan]` | Membungkus model dengan `nn.DataParallel(m)` saat tersedia >1 GPU (memecah 64 gambar/batch otomatis menjadi 32 gambar ke GPU 0 dan 32 gambar ke GPU 1 secara paralel). |
| `run_epoch(model, loader, criterion, optimizer, scaler, grad_clip)` | `[Buatan]` | Menjalankan **1 putaran penuh (1 Epoch)** melewati seluruh batch. Berfungsi ganda: jika `optimizer` diisi → mode **Training** (`model.train()`, backprop, update bobot); jika `optimizer=None` → mode **Validasi** (`model.eval()`, `torch.no_grad()`). Mengembalikan `(avg_loss, accuracy, macro_f1)`. |
| `optimizer.zero_grad(set_to_none=True)` | `[PyTorch]` | Menghapus sisa gradien dari batch sebelumnya sebelum menghitung gradien baru agar tidak menumpuk. `set_to_none=True` lebih hemat memori. |
| `torch.amp.autocast("cuda")` & `GradScaler` | `[PyTorch]` | **Automatic Mixed Precision (FP16):** Mempercepat komputasi matriks di Tensor Core GPU T4 hingga ~2× lebih cepat dan hemat VRAM. `GradScaler` mencegah gradien FP16 mengecil jadi 0 (*underflow*). |
| `nn.utils.clip_grad_norm_(params, grad_clip)` | `[PyTorch]` | **Gradient Clipping** (dipakai di `Exp 03`, `max_norm=1.0`): memotong norma gradien yang terlalu ekstrem agar proses *full unfreeze* tidak meledak/tidak stabil. |
| `get_early_stopping_patience(epochs)` | `[Buatan]` | Menghitung batas sabar (*patience*) Early Stopping secara proporsional terhadap durasi maksimal epoch (`8→3`, `10→4`, `20→6`, `30→8`). |
| `train_phase(...)` | `[Buatan]` | Orkestrator pelatihan multi-epoch: memanggil `run_epoch` (Train lalu Val), memanggil `scheduler.step()`, mencatat riwayat ke `history`, menyimpan salinan bobot terbaik (`copy.deepcopy`) setiap kali **`Val Macro-F1`** mencetak rekor baru (`> best_val_f1 + 1e-4`), dan menghentikan training otomatis saat `no_improve >= patience`. |
| `evaluate_on_test(model, state_dict, loader, criterion)` | `[Buatan]` | Memuat kembali **bobot terbaik** (bukan epoch terakhir), menjalankan inferensi sekali pada **686 citra Held-Out Test Set**, menghitung `test_loss`, `test_acc`, `test_macro_f1`, probabilitas Softmax (`y_probs`), serta rata-rata kecepatan inferensi (`ms/img`). |
| `torch.cuda.synchronize()` | `[PyTorch]` | Memaksa CPU menunggu hingga semua antrean komputasi GPU benar-benar selesai sebelum membaca `time.perf_counter()`, agar pengukuran latensi (`ms/img`) akurat 100%. |
| `torch.softmax(logits, dim=1)` | `[PyTorch]` | Mengubah skor mentah (*logits*) 4 kelas menjadi probabilitas `0.0–1.0` yang totalnya tepat `1.0` (100%) per gambar. |
| `free_gpu()` | `[Buatan]` | Memanggil `gc.collect()` dan `torch.cuda.empty_cache()` di akhir tiap eksperimen untuk membebaskan VRAM GPU agar eksperimen berikutnya tidak terkena *Out-Of-Memory (OOM)*. |

---

### Pipeline 6A, 6B, 6C — Eksekusi 3 Eksperimen Ablation (`Exp01`, `Exp02`, `Exp03`) (Cell 15, 17, 19)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `nn.CrossEntropyLoss(weight, label_smoothing)` | `[PyTorch]` | Fungsi kerugian utama klasifikasi multi-kelas (mengukur tingkat kesalahan + menghukum keras tebakan salah yang "sok yakin"). Parameter `label_smoothing` (`0.05` di Exp01/02, `0.08` di Exp03) melunakkan target 1.0 → 0.92 agar model tidak overfit dan kalibrasi probabilitasnya lebih sehat. |
| `torch.optim.AdamW(params, lr, weight_decay)` | `[PyTorch]` | Optimizer adaptif modern dengan *decoupled Weight Decay* (regularisasi L2 yang mengecilkan bobot berlebih agar model tidak sekadar menghafal data latih). |
| `CosineAnnealingLR(opt, T_max, eta_min)` | `[PyTorch]` | Penjadwal *Learning Rate* yang menurunkan LR secara mulus mengikuti setengah gelombang kosinus: langkah besar di awal untuk eksplorasi cepat, lalu langkah sangat halus di akhir agar tepat mendarat di lembah *loss* minimum. |
| `base_e3.load_state_dict(ALL_EXPERIMENTS["Exp01"]["best_state"])` | `[PyTorch]` | Implementasi teknik **LP-FT (*Linear Probing then Fine-Tuning*)** di `Exp 03`: memulai *full unfreeze* dari bobot *head* yang sudah terlatih di `Exp 01` (atau `Exp 02` pada LeNet-5) guna mencegah *catastrophic forgetting*. |

---

### Pipeline 6D — Visualisasi Kurva Training & Diagnosa Overfitting (Cell 21)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `np.argmax(hist["val_f1"]) + 1` | `[NumPy]` | Menemukan nomor epoch tepat saat `Val Macro-F1` tertinggi dicapai (titik garis merah vertikal `Best Ep`). |
| `ax.axhline(...)` & `ax.axvline(...)` | `[Matplotlib]` | Menggambar garis horizontal hijau (skor `Test Loss` / `Test Acc`), garis vertikal merah (`Best Ep`), dan garis abu-abu batas transisi `Stage 1 → Stage 2` pada `Exp 02`. |

---

### Pipeline 7 — Testing: Error Analysis, Confidence Histogram, & Grad-CAM (Cell 23)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `max(["Exp01", "Exp02", "Exp03"], key=...best_val_f1)` | `[Python]` | **Seleksi Model Ilmiah:** Memilih eksperimen pemenang murni berdasarkan skor validasi (`best_val_f1`), **tanpa mengintip Test Set**, agar evaluasi akhir objektif dan bebas bias. |
| `np.argsort(-confs[wrong_idx])[:4]` | `[NumPy]` | Mengurutkan kasus prediksi salah dari tingkat keyakinan (*confidence*) tertinggi ke terendah untuk menemukan **4 *hardest errors*** (gambar di mana model paling "terkecoh"). |
| `for _mod in best_model.modules(): _mod.inplace = False` | `[PyTorch]` | Mematikan mode `inplace=True` pada aktivasi (`ReLU`/`SiLU`) sebelum Grad-CAM agar PyTorch tidak memunculkan error modifikasi tensor saat menghitung gradien balik (*backward hook*). |
| `compute_gradcam(model, target_layer, img_tensor)` | `[Buatan]` | Menghasilkan peta panas (**Grad-CAM**) untuk *Explainable AI*: menghitung seberapa besar kontribusi setiap area gambar terhadap keputusan kelas model, membuktikan CNN melihat bercak/lesi daun dan bukan latar tanah/sawah. |
| `fwd_hook(module, inp, out)` & `register_forward_hook` | `[Buatan/PyTorch]` | "Penyadap" sementara yang dipasang pada `target_layer` untuk menangkap output *feature maps* (`activations`) sekaligus memanggil `out.retain_grad()` agar gradiennya tetap tersimpan setelah `backward()`. |
| `grad.mean(dim=(1, 2))` → `torch.relu((weights * act).sum(dim=0))` | `[PyTorch]` | Inti rumus matematika Grad-CAM: merata-ratakan gradien tiap kanal fitur sebagai bobot kepentingan, mengalikannya dengan *feature maps*, lalu membuang pengaruh negatif dengan `ReLU`. |
| `plt.cm.jet(cam_resized)` + `0.58 * img + 0.42 * heatmap` | `[Matplotlib]` | Mewarnai peta aktivasi (biru = tidak penting, merah = sangat diperhatikan) dan menumpuknya secara transparan (*overlay*) di atas foto daun asli. |

---

### Pipeline 8 — Evaluasi Model Komprehensif, Checkpoint, & Ekspor JSON (Cell 25)

| Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :---: | :--- |
| `classification_report(y_true, y_pred, target_names)` | `[Sklearn]` | Mencetak tabel lengkap **Precision, Recall, F1-Score, dan Support** (jumlah citra) untuk keempat kelas penyakit beserta rata-rata *Macro* dan *Weighted*. |
| `confusion_matrix(y_true, y_pred)` | `[Sklearn]` | Membuat matriks 4×4 yang menunjukkan jumlah prediksi benar (diagonal) dan pasangan penyakit yang saling tertukar (di luar diagonal). |
| `cm / cm.sum(axis=1, keepdims=True)` | `[NumPy]` | Menormalisasi tiap baris Confusion Matrix menjadi persentase (0–100%) sehingga angka pada diagonal langsung merepresentasikan **Recall (%) tiap kelas**. |
| `sns.heatmap(..., annot=True)` | `[Seaborn]` | Memvisualisasikan kedua Confusion Matrix (jumlah absolut & persentase) dalam bentuk peta warna yang mudah dibaca saat presentasi. |
| `precision_recall_fscore_support(..., average=None)` | `[Sklearn]` | Mengembalikan array Precision, Recall, dan F1-Score masing-masing kelas secara terpisah untuk digambar pada *grouped bar chart*. |
| `label_binarize(y_true, classes=[0,1,2,3])` | `[Sklearn]` | Mengubah label multi-kelas (0–3) menjadi matriks biner *One-vs-Rest (OvR)* agar kurva ROC dapat dihitung untuk setiap kelas melawan 3 kelas lainnya. |
| `roc_curve(...)` & `auc(fpr, tpr)` | `[Sklearn]` | Menghitung kurva **ROC** (*True Positive Rate* vs *False Positive Rate*) di berbagai ambang probabilitas dan luas area di bawahnya (**AUC**, sempurna = `1.0000`). |
| `torch.save(best_state, ckpt_path)` | `[PyTorch]` | Menyimpan bobot model terbaik ke disk dalam format `.pth` lalu menghitung ukuran filenya dalam Megabyte (`MB`) sebagai metrik keringkasan deployment. |
| `json.dump(export_json, f, indent=2)` | `[Python]` | Mengekspor seluruh ringkasan eksperimen (`params`, `epochs_run`, `early_stopping_log`, `test_acc`, `macro_f1`, `inference_ms`, `roc_auc`) ke file `*_results.json`. |

---

## BAGIAN B — NOTEBOOK EVALUASI PERBANDINGAN 4 MODEL (`05`)

File: [05_UTS2_Evaluasi_Perbandingan_4_Model.ipynb](file:///D:/Documents/Semester%205/Computer%20Vision/Praktik/UTS%202/notebooks/05_UTS2_Evaluasi_Perbandingan_4_Model.ipynb)

| Pipeline & Cell | Nama Fungsi / API | Jenis | Fungsi, Cara Kerja, & Alasan Pemakaian |
| :--- | :--- | :---: | :--- |
| **Pipeline 1** (Cell 02) | `parse_executed_notebook(model_label, nb_path)` | `[Buatan]` | Membaca file `.ipynb` hasil eksekusi Kaggle di `output-notebook/` sebagai JSON, lalu mengekstrak otomatis seluruh angka metrik (`Total Params`, `Size MB`, `Selected Exp`, `Errors/686`, seluruh tabel `Exp01–03`, dan `Precision/Recall/F1` tiap kelas) tanpa salin manual. |
| **Pipeline 1** (Cell 02) | `re.search(...)` & `re.match(...)` | `[Python]` | *Regular Expression* untuk menangkap pola teks angka dari log stdout dan potongan tabel pandas yang tersimpan di output cell notebook Kaggle. |
| **Pipeline 1** (Cell 02) | `df_sum.to_csv(...)` & `df_abl.to_csv(...)` | `[Pandas]` | Menyimpan hasil agregasi otomatis ke `ringkasan_perbandingan_4_model.csv` dan `ablation_4_model.csv` di folder `comparison_outputs/`. |
| **Pipeline 2** (Cell 04) | `axes[0].bar`, `axes[0].scatter`, `axes[0].annotate`, `axes[1].barh` | `[Matplotlib]` | **Grafik 1 (`01_perbandingan_akurasi_f1_4model.png`):** Grouped Bar perbandingan `Best Val F1`, `Test Acc`, `Test Macro-F1` + penanda bintang rekor puncak `EfficientNet-B0 Exp02 (97.67%)` + Horizontal Bar persentase reduksi error vs LeNet-5 (`-81.9%`). |
| **Pipeline 3** (Cell 06) | `df_abl.set_index("Eksperimen").loc[exps]` + `ax.plot` | `[Pandas/Matplotlib]` | **Grafik 2 (`02_progresi_ablation_exp01_02_03.png`):** Grafik garis progresi `Exp01 → Exp02 → Exp03` dengan offset label (`lbl_offsets`) bebas tumpang tindih untuk membuktikan lonjakan akurasi Transfer Learning saat di-fine-tune. |
| **Pipeline 4** (Cell 08) | `ax.set_xscale("log")`, `np.sqrt(size_mb)`, `ax.axvspan` | `[NumPy/Matplotlib]` | **Grafik 3 (`03_tradeoff_akurasi_vs_efisiensi.png`):** *Pareto Bubble Plot* (Akurasi vs Waktu Inferensi skala logaritmik vs Ukuran `.pth` skala akar kuadrat) dengan sorotan kuadran **Zona Optimal Deployment**. |
| **Pipeline 5** (Cell 10) | `ax.bar` + `ax.axvspan(1-0.45, 1+0.45)` | `[Matplotlib]` | **Grafik 4 (`04_perbandingan_per_kelas_f1_recall.png`):** Bar chart F1-Score & Recall per kelas penyakit yang menyoroti kelas tersulit **`Blast`** sebagai pembeda utama antara baseline dan Transfer Learning. |
| **Pipeline 6** (Cell 12) | 3-Panel `ax.bar` (`Params_M`, `Size_MB`, `Inference_ms`) | `[Matplotlib]` | **Grafik 5 (`05_perbandingan_efisiensi_komputasi.png`):** Komparasi langsung biaya komputasi (jumlah parameter, ukuran file `.pth`, dan latensi inferensi) untuk analisis kelayakan deployment server vs mobile. |
| **Pipeline 7** (Cell 14) | `np.linspace(0, 2*np.pi, N)`, `np.log10(...)`, `subplot_kw={"polar": True}` | `[NumPy/Matplotlib]` | **Grafik 6 (`06_radar_multikriteria_4model.png`):** Radar chart 5 kriteria (skala 0–100). Kecepatan & keringkasan dinormalisasi memakai **skala logaritmik terbalik** agar rentang lebar (`0,24 MB` s.d. `512 MB`) tetap proporsional. Panel kanan fokus pada duel finalis **ResNet-50 vs EfficientNet-B0**. |
| **Pipeline 8** (Cell 16) | `Image.open(cm_path)` + `df_sum["..."].idxmax()` | `[PIL/Pandas]` | **Grafik 7 (`07_galeri_confusion_matrix_4model.png`):** Menyusun galeri 2×2 gambar Confusion Matrix 4 model secara berdampingan, lalu mencetak kesimpulan & rekomendasi arsitektur otomatis berbasis data. |
