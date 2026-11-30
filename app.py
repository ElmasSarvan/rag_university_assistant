import streamlit as st
from src.generator import UniversityAssistant

st.set_page_config(
    page_title="Kastamonu Üni. & MMF Bilgi Asistanı",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Kastamonu Üniversitesi & MMF RAG Bilgi Asistanı")
st.caption(
    "Kastamonu Üniversitesi genel mevzuatları (Eğitim-Öğretim ve Sınav Yönetmeliği, ÇAP/Yandal, İME, Akademik Takvim) "
    "ile Mühendislik ve Mimarlık Fakültesi (MMF) bölüm müfredatları ve staj yönergeleri üzerinde çalışan kaynak doğrulamalı bilgi asistanı."
)


@st.cache_resource
def load_assistant():
    return UniversityAssistant()


try:
    assistant = load_assistant()
except Exception as e:
    st.error(f"Sistem başlatılırken hata oluştu: {e}")
    st.stop()

# Yan Menü
with st.sidebar:
    st.header("⚙️ Arama Ayarları")
    top_k = st.slider(
        "Getirilecek Belge Parçası (Top-K)",
        min_value=2,
        max_value=10,
        value=4,
        help="Sorguyla en alakalı kaç belge parçasının dil modeline gönderileceğini belirler."
    )

    doc_count = len(assistant.retriever.get_all_document_names())
    chunk_count = assistant.retriever.collection.count()
    st.info(f"📚 **Veri Tabanı Durumu:**\n- Toplam Belge: **{doc_count} PDF**\n- İndekslenmiş Parça: **{chunk_count} chunk**")

    st.divider()
    st.subheader("💡 Örnek Sorular")
    sample_questions = [
        "Mühendislik ve Mimarlık Fakültesinde hangi bölümler var?",
        "Bilgisayar Mühendisliği ve Elektrik-Elektronik Mühendisliği Çift Ana Dal eşdeğer dersleri nelerdir?",
        "Bilgisayar Mühendisliği 2021 revize müfredatında hangi dersler var?",
        "İşletmede Mesleki Eğitim (İME) şartları ve başvuru takvimi nedir?",
        "2026-2027 Akademik Takvim tarihleri nelerdir?"
    ]

    for q in sample_questions:
        if st.button(q, use_container_width=True):
            st.session_state["selected_question"] = q

    if st.button("🗑️ Sohbet Geçmişini Temizle", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# Sohbet Geçmişi Başlatma
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Kaynak Belgeler ve Sayfa Numaraları"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**{idx}. {src['source']}** — Sayfa: `{src['page']}` *(Benzerlik Skoru: {src['score']})*"
                    )
                    st.caption(src["text"][:300] + "...")

# Kullanıcı Girdisi
prompt = st.chat_input("Üniversite yönetmelikleri, müfredatlar veya staj esasları hakkında sorunuzu yazın...")
if "selected_question" in st.session_state:
    prompt = st.session_state.pop("selected_question")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        sources = []

        try:
            for chunk_text, retrieved_sources in assistant.ask_stream(prompt, top_k=top_k):
                full_response += chunk_text
                sources = retrieved_sources
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

            if sources:
                with st.expander("📄 Kaynak Belgeler ve Sayfa Numaraları"):
                    for idx, src in enumerate(sources, 1):
                        st.markdown(
                            f"**{idx}. {src['source']}** — Sayfa: `{src['page']}` *(Benzerlik Skoru: {src['score']})*"
                        )
                        st.caption(src["text"][:300] + "...")

            st.session_state["messages"].append({
                "role": "assistant",
                "content": full_response,
                "sources": sources
            })

        except Exception as e:
            st.error(f"Yanıt üretilirken bir hata oluştu: {e}")