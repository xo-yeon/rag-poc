# 공공정책 RAG PoC

정책브리핑의 2026년 복지·지원 정책 문서 10건으로 한국어 질문에 답하는 로컬 PoC입니다.
문서와 질문은 BAAI/bge-m3로 로컬에서 임베딩하고, SQLite와 sqlite-vec에서 코사인 거리로 가까운 청크를 검색합니다.
Claude API에는 질문과 유사도 기준을 통과한 청크 및 해당 출처의 제목·게시일·발행처를 보냅니다.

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

SQLite 확장 로딩을 지원하는 Python 3.12를 사용합니다. 아래 예시는 uv를 사용합니다.

```zsh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m rag.store
```

`.env`가 새 환경에 없다면 `.env.example`을 복사하고 `ANTHROPIC_API_KEY`를 입력합니다.
임베딩 모델은 첫 색인 생성 때 약 2.3 GB를 내려받아 Hugging Face 캐시에 저장합니다.
`data/documents.json`은 색인에 사용한 정책브리핑 텍스트와 출처 목록입니다.
원문을 다시 수집하려면 `.venv/bin/python -m rag.collect`를 먼저 실행합니다.
수집기는 공공누리 제1유형 마크를 확인하고 본문 텍스트를 저장합니다. [정책브리핑 저작권 정책](https://www.korea.kr/guide/copyRight.do)

`data/rag.sqlite3`에 검색용 청크와 1,024차원 벡터가 저장됩니다. 본문은 최대 500자로 자르고 100자씩 겹치게 분할합니다. 벡터에는 청크 내용과 문서 제목을 함께 반영합니다.
검색 기본값은 5개이며, `RAG_MIN_SCORE`로 코사인 유사도 기준값을 바꿀 수 있습니다. 초기값은 0.45입니다.
기본 생성 모델은 Claude Sonnet 5.5이며 `ANTHROPIC_MODEL`로 변경할 수 있습니다.
청크가 기준값을 통과하지 않거나 Claude가 근거를 인용하지 않으면 근거 부족 메시지를 표시합니다.

자료는 수집 시점의 정책 안내입니다. 실제 신청 가능 여부는 답변의 원문 링크에서 확인할 수 있습니다.

## Vercel 배포

[공개 프로토타입](https://rag-poc-seven.vercel.app) · [제출용 PDF](output/pdf/public-policy-rag-prototype.pdf)

Vercel에서 FastAPI 프레임워크로 배포합니다. 프로젝트의 Production 환경에 `ANTHROPIC_API_KEY`를 Secret으로 등록합니다.
배포 버전은 양자화한 다국어 E5 임베딩으로 SQLite를 검색하며, `data/rag-e5.sqlite3`에 배포용 벡터가 포함되어 있습니다. 모델 파일은 첫 검색 때 Hugging Face에서 받아 함수 인스턴스에 캐시합니다. Claude 답변, 인용 출처, 검색 청크는 웹 화면에서 확인할 수 있습니다.
공개 배포의 답변 요청(`POST /ask`)은 Vercel 방화벽에서 IP당 분당 4회로 제한합니다.

정책 문서가 바뀌면 배포용 SQLite 색인을 다시 생성합니다.

```zsh
uv pip install --python .venv/bin/python -r pyproject.toml
RAG_EMBEDDING_BACKEND=e5 .venv/bin/python -m rag.store
```
