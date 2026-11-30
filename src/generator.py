import os
import cohere
from dotenv import load_dotenv

try:
    from src.retriever import UniversityRetriever
except ImportError:
    from retriever import UniversityRetriever

load_dotenv()


class UniversityAssistant:
    def __init__(self, persist_directory: str = "chroma_db"):
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("COHERE_API_KEY bulunamadı! .env dosyasını kontrol edin.")

        self.co = cohere.ClientV2(api_key=api_key)
        self.retriever = UniversityRetriever(persist_directory=persist_directory)
        self.model = "command-r-08-2024"

    def _prepare_context(self, question: str, top_k: int = 6):
        if not question or not question.strip():
            raise ValueError("Lütfen geçerli bir soru girin.")

        kapsamli_kelimeler = [
            "müfredat", "dersler", "bütün", "tüm", "hepsi",
            "listele", "takvim", "bölümler", "yönetmelik", "revize", "akademik"
        ]
        if any(kelime in question.lower() for kelime in kapsamli_kelimeler):
            top_k = max(top_k, 12)

        retrieved_docs = self.retriever.search(question, top_k=top_k)
        if not retrieved_docs:
            return None, []

        selected_docs = retrieved_docs[:15]

        context_parts = []
        for idx, doc in enumerate(selected_docs, 1):
            context_parts.append(
                f"[Kaynak {idx} | Belge: {doc['source']} | Sayfa: {doc['page']}]\n{doc['text']}"
            )
        context_text = "\n\n---\n\n".join(context_parts)

        system_prompt = f"""Sen Kastamonu Üniversitesi genel mevzuatları ile Mühendislik ve Mimarlık Fakültesi (MMF) resmi belgeleri üzerinde çalışan uzman bir öğrenci bilgi asistanısın.

KURALLAR:
1. Aşağıda verilen "BELGE PARÇALARI" içindeki bilgilere dayanarak eksiksiz, net ve doğrudan cevap ver.
2. Belgelerde ilgili tarihler veya dersler yer alıyorsa bunları kesinlikle atlama, eksiksiz olarak listele.
3. Müfredat sorularında 1. Yarıyıldan 8. Yarıyıla kadar tüm zorunlu dersleri ve seçmeli gruplarını dönemlerine göre düzenli bir şekilde listele.
4. Akademik takvim sorularında takvime ait dönemsel tarihleri açık ve anlaşılır bir şekilde sun.
5. Cevabını açık, düzenli ve resmi bir dille Türkçe olarak sun.

BELGE PARÇALARI:
{context_text}"""

        return system_prompt, selected_docs

    def ask(self, question: str, top_k: int = 6):
        system_prompt, retrieved_docs = self._prepare_context(question, top_k=top_k)
        if not system_prompt:
            return {
                "answer": "Bu bilgi mevcut üniversite ve fakülte belgelerinde yer almamaktadır.",
                "sources": []
            }

        response = self.co.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0.0
        )

        return {
            "answer": response.message.content[0].text,
            "sources": retrieved_docs
        }

    def ask_stream(self, question: str, top_k: int = 6):
        system_prompt, retrieved_docs = self._prepare_context(question, top_k=top_k)
        if not system_prompt:
            yield "Bu bilgi mevcut üniversite ve fakülte belgelerinde yer almamaktadır.", []
            return

        stream = self.co.chat_stream(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0.0
        )

        for event in stream:
            if event.type == "content-delta":
                yield event.delta.message.content.text, retrieved_docs