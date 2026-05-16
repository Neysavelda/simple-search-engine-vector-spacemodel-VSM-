# ============================================================
# vsm.py - Vector Space Model untuk Information Retrieval
# Nama : R. Neysa Rahma Velda
# NIM  : 251511057
# Kelas : D3 - 1B
# ============================================================

import sys
import os
import math
import re
from collections import Counter

# STOPWORDS MANUAL
STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
    'for', 'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were',
    'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
    'will', 'would', 'could', 'should', 'may', 'might', 'shall', 'can',
    'not', 'no', 'nor', 'so', 'yet', 'both', 'either', 'neither',
    'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it',
    'we', 'they', 'what', 'which', 'who', 'whom', 'how', 'when',
    'where', 'why', 'all', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'than', 'too', 'very', 'just', 'as', 'its', 'into',
    'through', 'during', 'before', 'after', 'above', 'below', 'between',
    'out', 'off', 'over', 'under', 'again', 'then', 'once', 'here',
    'there', 'while', 'also', 'their', 'our', 'your', 'my', 'his', 'her'
}

# hapus akhiran umum bahasa Inggris
def simple_stem(word):
    suffixes = ['ational','tional','ation','ations','ness','ment','ments',
                'ful','ous','ive','ize','ing','edly','ingly','ed','er','ly',
                'ies','ied','ion','ions','al','ial','ers','ings','less']
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    if word.endswith('s') and len(word) > 4 and not word.endswith('ss'):
        return word[:-1]
    return word

# PREPROCESSING
def preprocess(text):
    text = text.lower()
    tokens = re.findall(r'[a-z]+', text)
    result = []
    for token in tokens:
        if token not in STOPWORDS and len(token) > 2:
            stemmed = simple_stem(token)
            if len(stemmed) > 2:
                result.append(stemmed)
    return result

# BACA DOKUMEN
def read_documents(base_file):
    documents = {}
    with open(base_file, 'r') as f:
        doc_names = [line.strip() for line in f if line.strip()]
    for doc_name in doc_names:
        if os.path.exists(doc_name):
            with open(doc_name, 'r', encoding='utf-8') as f:
                text = f.read()
            documents[doc_name] = preprocess(text)
            print(f"  [OK] {doc_name} ({len(documents[doc_name])} kata)")
        else:
            print(f"  [!] Tidak ditemukan: {doc_name}")
    return documents


# HITUNG TF-IDF
def compute_tf(word_list):
    tf = {}
    counts = Counter(word_list)
    for word, freq in counts.items():
        tf[word] = 1 + math.log10(freq)
    return tf

def compute_idf(documents):
    N = len(documents)
    idf = {}
    all_words = set(w for words in documents.values() for w in words)
    for word in all_words:
        n = sum(1 for words in documents.values() if word in words)
        idf[word] = math.log10(N / n)
    return idf

def compute_tfidf(documents):
    idf = compute_idf(documents)
    tfidf = {}
    for doc_name, words in documents.items():
        tf = compute_tf(words)
        tfidf[doc_name] = {word: tf_val * idf.get(word, 0)
                           for word, tf_val in tf.items()}
    return tfidf, idf

# INVERTED INDEX
# kata -> [(nomor_doc, bobot), ...]
def build_inverted_index(tfidf):
    index = {}
    for doc_name, word_weights in tfidf.items():
        num = ''.join(filter(str.isdigit, doc_name)) or doc_name
        for word, weight in word_weights.items():
            if word not in index:
                index[word] = []
            index[word].append((num, round(weight, 4)))
    return index

# COSINE SIMILARITY
# sim(doc, query) = (doc . query) / (|doc| x |query|)
def cosine_similarity(vec_doc, vec_query):
    dot = sum(vec_doc.get(w, 0) * v for w, v in vec_query.items())
    mag_doc   = math.sqrt(sum(v**2 for v in vec_doc.values()))
    mag_query = math.sqrt(sum(v**2 for v in vec_query.values()))
    if mag_doc == 0 or mag_query == 0:
        return 0.0
    return dot / (mag_doc * mag_query)

# EVALUASI QUERY
def evaluate_query(query_file, tfidf, idf):
    with open(query_file, 'r', encoding='utf-8') as f:
        query_text = f.read()
    print(f"  Query    : \"{query_text.strip()}\"")
    query_words = preprocess(query_text)
    print(f"  Kata kunci: {query_words}")
    if not query_words:
        print("  [!] Query kosong setelah preprocessing!")
        return {}
    query_tf = compute_tf(query_words)
    query_vector = {w: tf_val * idf.get(w, 0.1)
                    for w, tf_val in query_tf.items()}
    similarities = {}
    for doc_name, doc_vector in tfidf.items():
        similarities[doc_name] = round(cosine_similarity(doc_vector, query_vector), 4)
    return dict(sorted(similarities.items(), key=lambda x: x[1], reverse=True))

# SIMPAN OUTPUT
def save_index(index, filename="index.txt"):
    with open(filename, 'w') as f:
        for word in sorted(index.keys()):
            parts = [f"{doc},{w}" for doc, w in index[word]]
            f.write(f"{word}: {' '.join(parts)}\n")
    print(f"  [OK] {filename}")

def save_weights(tfidf, filename="weights.txt"):
    with open(filename, 'w') as f:
        for doc_name, ww in tfidf.items():
            terms = [f"{w}, {round(v,4)}" for w, v in sorted(ww.items())]
            f.write(f"{doc_name}: {' '.join(terms)}\n")
    print(f"  [OK] {filename}")

def save_response(similarities, filename="response.txt"):
    relevant = {d: s for d, s in similarities.items() if s > 0.001}
    with open(filename, 'w') as f:
        f.write(f"{len(relevant)}\n")
        for doc_name, sim in similarities.items():
            if sim > 0.001:
                f.write(f"{doc_name} {sim}\n")
    print(f"  [OK] {filename}")

# MAIN
def main():
    if len(sys.argv) < 3:
        print("Cara pakai: python vsm.py base.txt query1.txt")
        sys.exit(1)

    base_file  = sys.argv[1]
    query_file = sys.argv[2]

    print("\n========================================")
    print("  Vector Space Model - Information Retrieval")
    print("========================================\n")

    print("[1] Membaca dokumen...")
    documents = read_documents(base_file)
    if not documents:
        print("Tidak ada dokumen yang berhasil dibaca!"); sys.exit(1)
    print(f"    Total: {len(documents)} dokumen\n")

    print("[2] Menghitung TF-IDF...")
    tfidf, idf = compute_tfidf(documents)
    print(f"    {len(idf)} kata unik\n")

    print("[3] Membangun Inverted Index...")
    index = build_inverted_index(tfidf)
    print(f"    {len(index)} term\n")

    print(f"[4] Evaluasi query: {query_file}")
    similarities = evaluate_query(query_file, tfidf, idf)

    print("\n  === Ranking Dokumen ===")
    for rank, (doc, sim) in enumerate(similarities.items(), 1):
        bar = "█" * int(sim * 30)
        print(f"  {rank}. {doc:12s}  {sim:.4f}  {bar}")

    print("\n[5] Menyimpan output...")
    save_index(index)
    save_weights(tfidf)
    save_response(similarities)

    print("\n  Output: index.txt | weights.txt | response.txt")
    print("========================================\n")

if __name__ == "__main__":
    main()
