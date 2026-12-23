# 영양·건강 공공데이터 RAG

국가표준식품성분 DB 10.4(식품 3,366개), 한국인을 위한 식생활지침, 2025 영양소 섭취기준 개정 자료를 청크 3,389개로 나눠 Neon에 저장하고, 질문에 근거를 붙여 답하는 Streamlit PoC입니다. 수집 자료는 공공누리 제1유형(출처표시)입니다.

## 흐름

1. 질문 → pg_trgm 키워드 상위 30개 + pgvector 코사인 상위 30개
2. RRF(k=60)로 합쳐 상위 12개를 BGE 리랭커(`bge-reranker-v2-m3-int8`)로 재정렬, 관련도 `RAG_RERANK_MIN_SCORE`(기본 0.5) 이상 최대 5개 사용
3. 통과한 청크가 없으면 "근거를 찾지 못했습니다" — Claude 호출 0회
4. Claude Haiku가 인용과 함께 작성, Claude Sonnet이 조각별 근거를 검수(80점 이상 통과). 미달이면 `MAX_REWRITES`(기본 1)번 다시 쓰고, 끝까지 미달하면 근거가 확인된 문장만 표시
5. 통과한 답변은 Neon `answer_cache`에 저장해 같은 질문은 다시 호출하지 않음

임베딩(multilingual-e5-small INT8)과 리랭크는 로컬 ONNX 모델이라 API 비용이 없습니다. 크레딧은 Claude에서만 씁니다.

## 로컬 실행

```zsh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ingest.txt
cp .env.example .env            # ANTHROPIC_API_KEY, DATABASE_URL 입력
.venv/bin/python collect.py     # 공개자료 내려받기 (data/public/)
.venv/bin/python -m rag.ingest  # 청크·임베딩 후 Neon에 적재 (기존 색인 교체)
./run.sh                        # http://127.0.0.1:8501
```

## Vercel 배포

`vercel.json`의 `"framework": "container"`와 `Dockerfile`로 Streamlit을 컨테이너로 배포합니다. 이미지에 BGE와 E5 모델이 포함되어 있어 콜드 스타트에 모델을 받지 않습니다. 함수 메모리 한도(Hobby 2GB)에 맞춰 ONNX 메모리 아레나와 프리패킹을 끄고, 리랭크는 12개·256토큰·배치 2로 제한했습니다(컨테이너 실측 약 1.45GB).

```zsh
vercel deploy   # 미리보기
```

프로젝트 환경 변수에 `ANTHROPIC_API_KEY`, `DATABASE_URL`을 등록합니다.

## 검증과 한계

- 실제 질문 5종으로 검색 품질을 확인했습니다(메밀묵, 귀리, 칼슘 권장섭취량, 현미밥, 무관 질문 거절).
- 첫 질문은 모델 로딩 때문에 30~60초 걸릴 수 있습니다.
- 스캔 PDF·이미지 OCR은 아직 없습니다. 현재 자료는 모두 텍스트·엑셀입니다.
- 자료는 수집 시점의 공공데이터입니다. 원문 링크에서 확인하세요.
