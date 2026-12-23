import requests
import streamlit as st

API = "http://127.0.0.1:8000"
st.set_page_config(page_title="공공정책 RAG", page_icon="🔎")
st.title("공공정책 RAG")
st.caption("2026년 복지·지원 정책 자료를 검색하고 Claude가 근거를 붙여 답변합니다.")

try:
    health = requests.get(f"{API}/health", timeout=3)
    health.raise_for_status()
    index = health.json()
except requests.RequestException:
    st.error("FastAPI 또는 Neon 색인에 연결할 수 없습니다. 실행 절차는 README를 확인해 주세요.")
    st.stop()

with st.sidebar:
    st.header("검색 설정")
    st.write(f"문서 **{index['documents']}건** · 청크 **{index['chunks']}개**")
    st.caption(f"Neon pgvector · {index['embedding_model']}")
    top_k = st.slider("검색할 청크 수", 1, 10, 5)
    search_only = st.checkbox("검색 결과만 보기")
    st.caption(f"Claude에 전달하는 청크의 최소 코사인 유사도는 {index['min_score']:.2f}입니다.")

with st.form("question_form"):
    question = st.text_input(
        "정책에 대해 질문하세요",
        placeholder="예시 · 2026년 청년월세 지원은 한 달에 최대 얼마인가요?",
        max_chars=1000,
    )
    submitted = st.form_submit_button("검색" if search_only else "질문하기", type="primary")

if submitted:
    if not question.strip():
        st.warning("질문을 입력해 주세요.")
        st.stop()
    endpoint = "search" if search_only else "ask"
    with st.spinner("관련 자료를 찾는 중입니다…" if search_only else "관련 자료를 찾고 답변을 만드는 중입니다…"):
        try:
            response = requests.post(
                f"{API}/{endpoint}",
                json={"question": question, "top_k": top_k},
                timeout=120,
            )
            payload = response.json()
            if not response.ok:
                st.error(payload.get("detail", "요청을 처리하지 못했습니다."))
                st.stop()
        except (requests.RequestException, ValueError):
            st.error("API 응답을 받지 못했습니다. 잠시 후 다시 시도해 주세요.")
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
                    st.link_button("정책브리핑 원문", source["url"])
                    st.caption(f"{source['publisher']} · {source['published_at']} · 청크 {source['chunk_number']}")
                    for excerpt in source["excerpts"]:
                        st.text(excerpt)

    st.subheader("검색된 청크")
    for rank, chunk in enumerate(data["chunks"], start=1):
        with st.expander(f"{rank}. {chunk['title']} · {chunk['score']:.3f}"):
            st.link_button("정책브리핑 원문", chunk["url"])
            st.caption(f"{chunk['publisher']} · {chunk['published_at']} · 청크 {chunk['chunk_number']}")
            st.text(chunk["text"])
            st.link_button(chunk["license"], chunk["license_url"])
