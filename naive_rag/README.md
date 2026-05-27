# Naive RAG 테스트 (LangChain + FAISS)

가장 단순한 형태의 RAG 파이프라인 예제. 마크다운 문서를 청크로 나눠 FAISS에 인덱싱하고,
질의 시 관련 청크를 검색해 OpenAI 모델에 컨텍스트로 전달한다.

## 사전 준비

1. **OpenAI API 키 재발급**
   채팅으로 키를 공유하면 노출되므로, https://platform.openai.com/api-keys 에서
   기존 키를 폐기(revoke)하고 새 키를 발급받는다.

2. **.env 파일 생성**

   ```powershell
   Copy-Item .env.example .env
   notepad .env   # OPENAI_API_KEY 값 입력
   ```

## 설치

```powershell
cd C:\SOURCE_CODE\2026\langchain_test\naive_rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> `faiss-cpu` 설치에 실패하면 Python 3.12 환경에서 다시 시도하거나, plan 문서의 Fallback 섹션을 참고.

## 실행

```powershell
# 1) 인덱스 생성 (data/ 폴더의 모든 .md 파일 대상)
python ingest.py

# 2) 질의 REPL
python query.py
```

### 예시 질문

- `RAG가 뭐의 약자야?`           → "Retrieval-Augmented Generation"
- `FAISS는 누가 개발했어?`       → "Facebook AI Research"
- `LCEL이 뭐야?`                  → "LangChain Expression Language"
- `오늘 점심 메뉴 추천해줘`       → "문서에서 찾을 수 없습니다"

## 구조

```
naive_rag/
├── data/sample.md      # 인덱싱 대상 문서
├── _docs/execution_flow.html  # 실행 흐름 시각화 문서
├── ingest.py           # 로드 -> 청크 -> 임베딩 -> FAISS 저장
├── query.py            # FAISS 로드 -> 검색 -> LLM 응답 (REPL)
├── faiss_index/        # ingest.py 실행 후 자동 생성
├── requirements.txt
├── .env / .env.example
└── .gitignore
```

## 직접 문서 추가

`data/` 폴더에 `.md` 파일을 추가한 뒤 `python ingest.py`를 다시 실행하면 된다.
다른 형식(PDF 등)을 쓰려면 `ingest.py`의 `DirectoryLoader` 글롭과 `loader_cls`를 바꾸면 된다.
