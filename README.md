# 공공정책 RAG PoC

정책브리핑의 2026년 복지·지원 정책 문서 10건으로 한국어 질문에 답하는 로컬 PoC입니다.
문서와 질문은 multilingual-e5-large로 로컬에서 임베딩하고, Neon Postgres(pgvector)에서 코사인 거리로 가까운 청크를 검색합니다.
Claude API에는 질문과 리랭크 기준을 통과한 청크 및 해당 출처의 제목·게시일·발행처를 보냅니다.

## 실행

프로젝트 위치는 `~/Desktop/project/rag-poc`입니다. 환경과 색인을 준비한 현재 Mac에서는 아래 명령으로 FastAPI와 Streamlit을 함께 실행할 수 있습니다.

```zsh
cd ~/Desktop/project/rag-poc
./run.sh
```

- [질문 화면](http://127.0.0.1:8501)에서 검색된 청크와 코사인 유사도, 답변에 실제 인용된 출처를 확인할 수 있습니다. **검색 결과만 보기**를 선택하면 Claude 호출 없이 벡터 검색을 확인할 수 있습니다.
- [FastAPI API 문서](http://127.0.0.1:8000/docs)에서 `POST /search`, `POST /ask`, `GET /health`를 실행할 수 있습니다.
- `Ctrl+C`로 두 프로세스를 종료합니다.

```zsh
curl -s http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"2026년 청년월세 지원은 한 달에 최대 얼마이고, 얼마나 오래 받을 수 있어?","top_k":5}'
```

## 환경과 색인 다시 만들기

Neon 프로젝트에서 pgvector를 쓸 수 있는 Postgres를 만들고 연결 문자열을 `.env`의 `DATABASE_URL`에 넣습니다. `.env.example`을 참고하세요.

```zsh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m rag.store   # data/documents.json을 청크로 나눠 임베딩하고 Neon에 저장
```

- 크레딧은 Claude에서만 씁니다. 임베딩(multilingual-e5-large, 1,024차원)과 리랭크(bge-reranker-v2-m3-int8)는 로컬 모델이라 비용이 없습니다.
- 검색: pg_trgm 키워드 상위 30개 + pgvector 코사인 상위 30개 → RRF(k=60) → 상위 20개를 BGE로 리랭크 → 점수 `RAG_RERANK_MIN_SCORE`(기본 0.5) 이상인 최대 5개만 사용합니다. 통과한 청크가 없으면 Claude 호출 없이 근거 부족 메시지를 표시합니다.
- 답변은 Claude Haiku(`ANTHROPIC_MODEL`)가 통과한 청크만 보고 인용과 함께 작성하고, Claude Sonnet(`CLAUDE_EVAL_MODEL`)이 조각별로 인용 근거와 대조해 100점 만점으로 검수합니다. 80점 이상이고 문제 조각이 없으면 표시합니다.
- 미달하면 `MAX_REWRITES`(기본 1)번까지 다시 쓰고, 끝까지 미달하면 최고점 답변에서 근거가 확인된 문장만 보여 줍니다.
- 답변이 나온 질문은 Neon `answer_cache`에 저장해 같은 질문은 Claude를 다시 호출하지 않습니다. 색인을 다시 만들면 캐시도 비워집니다.
- 원문을 다시 수집하려면 `.venv/bin/python -m rag.collect`를 먼저 실행합니다. [정책브리핑 저작권 정책](https://www.korea.kr/guide/copyRight.do)

자료는 수집 시점의 정책 안내입니다. 실제 신청 가능 여부는 답변의 원문 링크에서 확인할 수 있습니다.

## Vercel 배포

[공개 프로토타입](https://rag-poc-seven.vercel.app) · [제출용 PDF](output/pdf/public-policy-rag-prototype.pdf)

Vercel에서 FastAPI 프레임워크로 배포합니다. 프로젝트의 Production 환경에 `ANTHROPIC_API_KEY`, `DATABASE_URL`을 Secret으로 등록합니다.
배포 버전은 양자화한 다국어 E5 임베딩으로 Neon pgvector를 검색합니다. 모델 파일은 첫 검색 때 Hugging Face에서 받아 함수 인스턴스에 캐시합니다. Claude 답변, 인용 출처, 검색 청크는 웹 화면에서 확인할 수 있습니다.
공개 배포의 답변 요청(`POST /ask`)은 Vercel 방화벽에서 IP당 분당 4회로 제한합니다.

정책 문서가 바뀌면 `python -m rag.store`를 다시 실행해 Neon 색인을 갱신합니다.
