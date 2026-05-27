"""문서를 로드해 청크로 나눈 뒤 FAISS 벡터 인덱스로 저장한다.

[전체 흐름]
  data/*.md 파일들  ──(1)로드──>  Document 리스트
                    ──(2)분할──>  작은 청크(Chunk) 리스트
                    ──(3)임베딩─>  각 청크를 숫자 벡터로 변환
                    ──(4)저장──>  FAISS 인덱스 파일(faiss_index/)

이 스크립트는 "검색 가능한 형태로 문서를 미리 준비"하는 역할만 한다.
실제 질문에 답하는 건 query.py가 담당.
"""
from pathlib import Path

from dotenv import load_dotenv
# DirectoryLoader: 폴더 안의 여러 파일을 한 번에 읽는 LangChain 유틸
# TextLoader: 각 파일을 텍스트로 읽어 Document 객체로 변환
from langchain_community.document_loaders import DirectoryLoader, TextLoader
# FAISS: Facebook에서 만든 벡터 유사도 검색 라이브러리.
#        수십만~수백만 개 벡터 중 "가장 비슷한 N개"를 빠르게 찾아준다.
from langchain_community.vectorstores import FAISS
# OpenAIEmbeddings: 텍스트를 고차원 숫자 벡터로 바꿔주는 OpenAI 임베딩 모델 래퍼
from langchain_openai import OpenAIEmbeddings
# RecursiveCharacterTextSplitter: 긴 문서를 의미 단위에 가깝게 잘라주는 분할기
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 이 파일이 있는 폴더를 기준으로 data/ 와 faiss_index/ 경로를 잡는다.
# (어디서 실행해도 동작하게 하기 위함)
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"            # 원본 문서가 들어있는 폴더
INDEX_DIR = ROOT / "faiss_index"    # 만들어진 벡터 인덱스가 저장될 폴더


def main() -> None:
    # .env 파일에 적힌 OPENAI_API_KEY 등을 환경변수로 로드.
    # OpenAIEmbeddings는 내부적으로 이 키를 읽어 OpenAI API를 호출한다.
    load_dotenv(ROOT / ".env")

    # ─────────────────────────────────────────────────────────────
    # (1) 문서 로드: data/ 폴더 안의 모든 .md 파일을 읽어들인다.
    # ─────────────────────────────────────────────────────────────
    loader = DirectoryLoader(
        str(DATA_DIR),
        glob="**/*.md",                          # 하위 폴더 포함 모든 .md 파일
        loader_cls=TextLoader,                   # 각 파일을 텍스트로 읽음
        loader_kwargs={"encoding": "utf-8"},     # 한글 깨짐 방지
        show_progress=True,
    )
    # docs: 각 .md 파일 하나가 Document 객체 1개로 변환된 리스트.
    # Document는 page_content(본문 문자열) + metadata(파일 경로 등)를 가진다.
    docs = loader.load()
    print(f"[1/3] 문서 {len(docs)}개 로드 완료")

    # ─────────────────────────────────────────────────────────────
    # (2) 청크 분할: 긴 문서를 작은 조각(chunk)으로 자른다.
    #
    # 왜? - 임베딩 모델은 입력 길이 제한이 있고,
    #      - 검색 시에도 "관련 부분만 정확히" 찾으려면 청크가 작아야 한다.
    # 너무 잘게 자르면 문맥이 부족하고, 너무 크게 자르면 노이즈가 늘어남.
    # ─────────────────────────────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,        # 한 청크 최대 500자
        chunk_overlap=50,      # 인접 청크끼리 50자 겹침 -> 경계에서 잘리는 문맥 보존
        # 구분자 우선순위: 빈 줄 -> 줄바꿈 -> 일본/한글 마침표 -> 영문 마침표 -> 공백 -> 글자 단위
        # 위에서부터 시도해서 자연스러운 지점에서 자른다.
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    splits = splitter.split_documents(docs)
    print(f"[2/3] 청크 {len(splits)}개 생성")

    # ─────────────────────────────────────────────────────────────
    # (3) 임베딩 + (4) FAISS 인덱스 생성을 한 번에.
    #
    # FAISS.from_documents(...) 내부에서:
    #   - 각 청크 텍스트를 OpenAI API에 보내 벡터로 변환 (네트워크 호출 발생!)
    #   - 변환된 벡터들을 FAISS의 검색용 자료구조에 삽입
    # ─────────────────────────────────────────────────────────────
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(splits, embeddings)

    # 만들어진 인덱스를 디스크에 저장.
    # query.py는 이 폴더를 읽어서 재사용한다 (매번 임베딩 다시 안 만들어도 됨).
    vectorstore.save_local(str(INDEX_DIR))
    print(f"[3/3] 인덱스 저장 완료 -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
