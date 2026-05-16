# Vector Space Model (VSM)
**Tugas Aljabar Linear — Teknik Informatika Politeknik Negeri Bandung**
Nama  : R. Neysa Rahma Velda
Kelas : D3 - Teknik Informatika
NIM   : 251511057

## Deskripsi
Program Python yang mengimplementasikan **Vector Space Model (VSM)** untuk sistem temu balik informasi (*Information Retrieval*).

Program ini:
- Membaca kumpulan dokumen teks
- Melakukan preprocessing (bersihkan teks)
- Menghitung bobot **TF-IDF** tiap kata
- Menghitung **cosine similarity** antara query dan dokumen
- Menampilkan **ranking dokumen** berdasarkan relevansi query

---

## Instalasi

Tidak perlu install library tambahan! Program hanya menggunakan library bawaan Python (`math`, `re`, `collections`).

Pastikan Python 3 sudah terinstall:
```bash
python --version
```

---

## Cara Menjalankan Program

```bash
python vsm.py base.txt query1.txt
python vsm.py base.txt query2.txt
python vsm.py base.txt query3.txt
```

Ganti `query1.txt` dengan file query yang ingin diuji.

---

## Struktur File

```
vsm/
├── vsm.py           # Program utama
├── requirements.txt # Dependensi (tidak ada library tambahan)
├── README.md        # Dokumentasi ini
├── base.txt         # Daftar nama file dokumen
├── doc1.txt         # Dokumen 1: Machine Learning
├── doc2.txt         # Dokumen 2: Climate Change
├── doc3.txt         # Dokumen 3: Database
├── doc4.txt         # Dokumen 4: Space Exploration
├── doc5.txt         # Dokumen 5: Music
├── query1.txt       # Query: machine learning & AI
├── query2.txt       # Query: climate change
├── query3.txt       # Query: fast rock guitar solo creates powerful sound
├── index.txt        # [OUTPUT] Inverted index
├── weights.txt      # [OUTPUT] Bobot TF-IDF tiap dokumen
└── response.txt     # [OUTPUT] Ranking hasil pencarian
```

---

## Penjelasan Algoritma

### 1. Preprocessing
Setiap dokumen dan query diproses dengan langkah:
- **Lowercase** — semua huruf dijadikan kecil
- **Tokenisasi** — teks dipecah menjadi kata-kata
- **Hapus stopwords** — kata umum tidak penting dihapus (the, is, and, dll)
- **Stemming** — kata dipotong ke bentuk dasarnya (learning → learn, databases → databas)

### 2. TF-IDF (Term Frequency - Inverse Document Frequency)
Bobot kepentingan sebuah kata dalam dokumen dihitung dengan:

```
TF  = 1 + log10(frekuensi kata dalam dokumen)
IDF = log10(total dokumen / jumlah dokumen yang mengandung kata)
TF-IDF = TF × IDF
```

- **TF** tinggi = kata sering muncul di dokumen ini
- **IDF** tinggi = kata jarang muncul di semua dokumen (unik/penting)

### 3. Inverted Index
Struktur data yang memetakan setiap kata ke daftar dokumen yang mengandungnya beserta bobotnya:
```
machine: 1,0.699
learn:   1,0.699
climate: 2,0.699
guitar:  5,0.699
```

### 4. Cosine Similarity
Mengukur kemiripan antara vektor dokumen dan vektor query:
```
similarity = (doc · query) / (|doc| × |query|)
```
Nilai antara 0 (tidak mirip) hingga 1 (sangat mirip).

---

## Contoh Output

### Query 1 — Machine Learning & AI
```
python vsm.py base.txt query1.txt
```
```
[4] Evaluasi query: query1.txt
  Query    : "machine learning neural network AND artificial intelligence"
  Kata kunci: ['machine', 'learn', 'neur', 'network', 'artifici', 'intelligence']

  === Ranking Dokumen ===
  1. doc1.txt      0.5237  ███████████████
  2. doc2.txt      0.0000
  3. doc3.txt      0.0000
  4. doc4.txt      0.0000
  5. doc5.txt      0.0000
```

**response.txt:**
```
1
doc1.txt 0.5237
```

---

### Query 2 — Climate Change
```
python vsm.py base.txt query2.txt
```
```
[4] Evaluasi query: query2.txt
  Query    : "climate change global warming renewable energy"
  Kata kunci: ['climate', 'change', 'glob', 'warm', 'renewable', 'energy']

  === Ranking Dokumen ===
  1. doc2.txt      0.3909  ███████████
  2. doc1.txt      0.0000
  3. doc3.txt      0.0000
  4. doc4.txt      0.0000
  5. doc5.txt      0.0000
```

**response.txt:**
```
1
doc2.txt 0.3909
```

---

### Query 3 — Music & Guitar
```
python vsm.py base.txt query3.txt
```
```
[4] Evaluasi query: query3.txt
  Query    : "fast rock guitar solo creates powerful sound"
  Kata kunci: ['fast', 'rock', 'guitar', 'solo', 'create', 'power', 'sound']

  === Ranking Dokumen ===
  1. doc5.txt      0.3962  ███████████
  2. doc3.txt      0.0251
  3. doc1.txt      0.0000
  4. doc2.txt      0.0000
  5. doc4.txt      0.0000
```

**response.txt:**
```
2
doc5.txt 0.3962
doc3.txt 0.0251
```

---

### index.txt (sebagian)
```
guitar:  5,0.699
learn:   1,0.699
machine: 1,0.699
climate: 2,0.699
database:3,0.699
```

### weights.txt (sebagian)
```
doc1.txt: artifici, 0.699 learn, 0.699 machine, 0.699 ...
doc2.txt: climate, 0.699 renew, 0.699 warm, 0.699 ...
doc5.txt: guitar, 0.699 music, 0.699 rock, 0.699 ...
```

> **Catatan:** File output (index.txt, weights.txt, response.txt) akan ditimpa setiap kali program dijalankan dengan query berbeda.