import os
import time
import glob
import chromadb
import cohere
from dotenv import load_dotenv

try:
    from src.parser import extract_and_chunk_pdf
except ImportError:
    from parser import extract_and_chunk_pdf

load_dotenv()


class UniversityRetriever:
    def __init__(self, persist_directory: str = "chroma_db"):
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY bulunamadı! .env dosyasını kontrol edin.")

        self.co = cohere.ClientV2(api_key=api_key)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="university_docs",
            metadata={"hnsw:space": "cosine"}
        )

    def index_documents(self, data_dir: str = "data"):
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Veri klasörü bulunamadı: {data_dir}")

        pdf_files = sorted(glob.glob(os.path.join(data_dir, "*.pdf")))
        if not pdf_files:
            print(f"{data_dir} klasöründe hiç PDF dosyası bulunamadı.")
            return

        existing_data = self.collection.get(include=["metadatas"])
        existing_sources = {
            meta["source"]
            for meta in existing_data.get("metadatas", [])
            if meta and "source" in meta
        }

        print(f"Veritabanında zaten {len(existing_sources)} dosya kayıtlı.")
        new_files = [f for f in pdf_files if os.path.basename(f) not in existing_sources]
        print(f"Yeni indekslenecek dosya sayısı: {len(new_files)}")

        for file_idx, pdf_path in enumerate(new_files, 1):
            filename = os.path.basename(pdf_path)
            print(f"[{file_idx}/{len(new_files)}] İşleniyor: {filename}")

            chunks = extract_and_chunk_pdf(pdf_path)
            if not chunks:
                continue

            texts = [c["text"] for c in chunks]
            metadatas = [
                {
                    "source": c.get("source") or c.get("metadata", {}).get("source", filename),
                    "page": c.get("page") or c.get("metadata", {}).get("page", 1),
                }
                for c in chunks
            ]
            ids = [
                f"{filename}_p{m['page']:03d}_c{i:03d}"
                for i, m in enumerate(metadatas)
            ]

            batch_size = 90
            all_embeddings = []
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start:start + batch_size]
                response = self.co.embed(
                    texts=batch_texts,
                    model="embed-multilingual-v3.0",
                    input_type="search_document",
                    embedding_types=["float"]
                )
                all_embeddings.extend(response.embeddings.float_)
                time.sleep(1.6)

            self.collection.add(
                ids=ids,
                embeddings=all_embeddings,
                documents=texts,
                metadatas=metadatas
            )

        total_chunks = self.collection.count()
        print(f"\nToplam kayıtlı parça sayısı: {total_chunks} ({len(pdf_files)}/{len(pdf_files)} dosya tamamlandı!)")

    @staticmethod
    def _normalize_tr(text: str) -> str:
        return (
            text.lower()
            .replace("ü", "u")
            .replace("ö", "o")
            .replace("ı", "i")
            .replace("ş", "s")
            .replace("ç", "c")
            .replace("ğ", "g")
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Arama sorgusu boş olamaz.")

        response = self.co.embed(
            texts=[query],
            model="embed-multilingual-v3.0",
            input_type="search_query",
            embedding_types=["float"]
        )
        query_embedding = response.embeddings.float_[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        semantic_docs = []
        if results and results.get("documents") and results["documents"][0]:
            for text, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                similarity_score = round(1 - dist, 4)
                semantic_docs.append({
                    "text": text,
                    "source": meta.get("source", "Bilinmeyen Kaynak"),
                    "page": meta.get("page", 1),
                    "score": similarity_score
                })

        norm_query = self._normalize_tr(query)
        target_roots = [
            "cap", "cift", "yandal", "ime", "staj",
            "takvim", "akademik", "bitirme", "mufredat", "revize", "ogretim", "ders"
        ]
        matched_keywords = [root for root in target_roots if root in norm_query]

        exact_file_docs = []
        seen_contents = set()

        if matched_keywords:
            dept_filters = [
                d for d in ["bilgisayar", "biyomedikal", "elektrik", "genetik", "gida", "insaat", "makine", "metalurji", "peyzaj", "cevre"]
                if d in norm_query
            ]
            year_filters = [y for y in ["2015", "2016", "2017", "2018", "2019", "2021", "2024", "2025", "2026", "2027"] if y in norm_query]

            for doc_name in self.get_all_document_names():
                norm_name = self._normalize_tr(doc_name)

                if not any(kw in norm_name for kw in matched_keywords):
                    continue
                if dept_filters and not any(d in norm_name for d in dept_filters):
                    continue
                if year_filters and not any(y in norm_name for y in year_filters):
                    continue

                matched = self.collection.get(
                    where={"source": doc_name},
                    include=["documents", "metadatas"]
                )
                combined = list(zip(
                    matched.get("ids", []),
                    matched.get("documents", []),
                    matched.get("metadatas", [])
                ))
                combined.sort(key=lambda item: item[0])

                for _, text, meta in combined:
                    if text not in seen_contents:
                        exact_file_docs.append({
                            "text": text,
                            "source": meta.get("source", doc_name),
                            "page": meta.get("page", 1),
                            "score": 0.9800
                        })
                        seen_contents.add(text)

        final_docs = list(exact_file_docs)
        for doc in semantic_docs:
            if doc["text"] not in seen_contents:
                final_docs.append(doc)
                seen_contents.add(doc["text"])

        return final_docs

    def get_all_document_names(self) -> list[str]:
        all_data = self.collection.get(include=["metadatas"])
        sources = {
            meta["source"]
            for meta in all_data.get("metadatas", [])
            if meta and "source" in meta
        }
        return sorted(sources)


if __name__ == "__main__":
    retriever = UniversityRetriever()
    retriever.index_documents("data")