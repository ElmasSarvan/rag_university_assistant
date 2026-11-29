import os
import sys
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from generator import UniversityAssistant

st.set_page_config(
    page_title="Kastamonu Üni. MMF Bilgi Asistanı",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Kastamonu Üniversitesi MMF Bilgi Asistanı")
st.caption("Mühendislik ve Mimarlık Fakültesi resmi belgelerine dayalı RAG destekli öğrenci asistanı")

with st.sidebar:
    st.header("ℹ️ Sistem Bilgisi")
    st.info(
        "Bu asistan yalnızca fakültenin resmi yönergeleri, akademik takvimi, "
        "müfredatları ve staj/İME belgeleri üzerinden kaynaklı yanıt üretir."
    )
    # Varsayılan değeri 3 yaparak yanıt hızını 2 kat artırdık
    top_k = st.slider("Referans Alınacak Belge Sayısı (Top-K)", min_value=2, max_value=6, value=3)

    st.markdown("---")
    st.markdown("**💡 Örnek Sorular:**")
    ornek_sorular = [
        "İşletmede Mesleki Eğitim (İME) nedir ve şartları nelerdir?",
        "Yaz dönemi staj başvuruları nasıl yapılır?",
        "Bilgisayar Mühendisliği 2021 revize müfredatında hangi dersler var?",
        "Çift Ana Dal (ÇAP) ve Yan Dal başvuru koşulları nelerdir?",
        "Bitirme projesi yazım kılavuzuna göre sayfa düzeni nasıl olmalıdır?"
    ]
    for s in ornek_sorular:
        if st.button(s, use_container_width=True):
            st.session_state["secili_soru"] = s

    st.markdown("---")
    if st.button("🗑️ Sohbet Geçmişini Temizle", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

@st.cache_resource
def load_assistant():
    return UniversityAssistant(persist_directory="chroma_db")

try:
    assistant = load_assistant()
except Exception as e:
    st.error(f"Sistem başlatılırken hata oluştu: {e}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Merhaba! Kastamonu Üniversitesi Mühendislik ve Mimarlık Fakültesi ile ilgili ders programları, müfredatlar, staj, İME, ÇAP/Yan Dal veya akademik takvim hakkında bana soru sorabilirsin.",
            "sources": []
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Kullanılan Resmi Kaynaklar"):
                for src in msg["sources"]:
                    st.markdown(f"- **{src['source']}** (Sayfa {src['page']}) — *Benzerlik: {src['score']}*")

prompt = st.chat_input("Fakülte ile ilgili sorunuzu yazın...")
if "secili_soru" in st.session_state:
    prompt = st.session_state.pop("secili_soru")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("İlgili belgeler bulunuyor..."):
                token_gen, sources = assistant.ask_stream(prompt, top_k=top_k)

            # Kelimeler üretildiği anda ekrana akar (bekleme yok)
            answer = st.write_stream(token_gen)

            if sources:
                with st.expander("📚 Kullanılan Resmi Kaynaklar"):
                    for src in sources:
                        st.markdown(f"- **{src['source']}** (Sayfa {src['page']}) — *Benzerlik: {src['score']}*")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })
        except Exception as e:
            st.error(f"Hata: {e}")