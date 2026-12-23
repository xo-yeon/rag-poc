import streamlit as st
from fastapi import HTTPException

from rag import search
from rag.api import Question, ask, search_only
from rag.store import DatabaseError, summary

st.set_page_config(page_title="영양·건강 공공데이터 RAG", page_icon="🔎")
st.title("영양·건강 공공데이터 RAG")
st.caption("영양·건강 공공데이터(식품성분 DB, 식생활지침, 영양소 섭취기준)를 검색하고 Claude가 근거를 붙여 답변합니다.")

@st.cache_data(ttl=300)
def index_summary():
    return {**summary(), "min_score": search.RERANK_MIN_SCORE}


try:
    index = index_summary()
except (DatabaseError, ValueError):
    st.error("Neon 색인에 연결할 수 없습니다. DATABASE_URL과 색인(python -m rag.ingest)을 확인해 주세요.")
    st.stop()

with st.sidebar:
    st.header("검색 설정")
    st.write(f"문서 **{index['documents']}건** · 청크 **{index['chunks']}개**")
    st.caption(f"Neon pgvector · {index['embedding_model']}")
    top_k = st.slider("검색할 청크 수", 1, 10, 5)
    search_only_mode = st.checkbox("검색 결과만 보기")
    st.caption(f"Claude에 전달하는 청크의 최소 리랭크 관련도는 {index['min_score']:.2f}입니다.")

with st.form("question_form"):
    question = st.text_input(
        "식품 영양과 식생활에 대해 질문하세요",
        placeholder="예시 · 메밀묵의 열량과 단백질은 얼마인가요?",
        max_chars=1000,
    )
    submitted = st.form_submit_button("검색" if search_only_mode else "질문하기", type="primary")

if submitted:
    if not question.strip():
        st.warning("질문을 입력해 주세요.")
        st.stop()
    with st.spinner("관련 자료를 찾는 중입니다…" if search_only_mode else "관련 자료를 찾고 답변을 만드는 중입니다…"):
        try:
            payload = (search_only if search_only_mode else ask)(Question(question=question, top_k=top_k))
        except HTTPException as exc:
            st.error(exc.detail)
            st.stop()
    st.session_state["last_result"] = (question, payload)

if "last_result" in st.session_state:
    previous_question, data = st.session_state["last_result"]
    st.divider()
    st.caption(f"질문 · {previous_question}")
    if "answer" in data:
        st.subheader("답변")
        st.markdown(data["answer"])
        if data["model"]:
            st.caption(data["model"])
        check = data.get("evaluation")
        if check and check.get("error"):
            st.caption(f"Claude 검수: {check['error']}")
        elif check:
            note = f"Claude 검수 {check['score']}/100 · " + ("통과" if check["passed"] else "기준 미달 — 근거가 확인된 문장만 표시") + f" · 평가 {check['attempts']}회" + (" · 저장된 답변" if data.get("cached") else "")
            (st.caption if check["passed"] else st.warning)(note)
        if data["citations"]:
            st.subheader("답변에 인용된 출처")
            for source in data["citations"]:
                with st.expander(f"[{source['number']}] {source['title']}"):
                    st.link_button("원문 출처", source["url"])
                    st.caption(f"{source['publisher']} · {source['published_at']} · {source['locator']}")
                    for excerpt in source["excerpts"]:
                        st.text(excerpt)

    st.subheader("검색된 청크")
    for rank, chunk in enumerate(data["chunks"], start=1):
        with st.expander(f"{rank}. {chunk['title']} · {chunk['score']:.3f}"):
            st.link_button("원문 출처", chunk["url"])
            st.caption(f"{chunk['publisher']} · {chunk['published_at']} · {chunk['locator']}")
            st.text(chunk["text"])
            st.link_button(chunk["license"], chunk["license_url"])
