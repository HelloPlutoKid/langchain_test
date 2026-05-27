"""FAISS 인덱스에서 관련 청크를 검색해 LLM에게 컨텍스트로 전달한다.

[전체 흐름 — 질문 하나가 처리되는 과정]
  사용자 질문
    ──(1)임베딩──>  질문도 벡터로 변환
    ──(2)검색────>  FAISS에서 가장 비슷한 청크 k개 추출  (retriever)
    ──(3)포맷────>  청크들을 하나의 컨텍스트 문자열로 합침
    ──(4)프롬프트>  "컨텍스트 + 질문"을 프롬프트 템플릿에 끼워넣음
    ──(5)LLM────>  ChatGPT에 보내서 답변 생성
    ──(6)파싱────>  결과 문자열만 뽑아냄
  최종 답변

ingest.py가 만들어 둔 faiss_index/ 폴더가 반드시 먼저 존재해야 한다.
"""
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
# StrOutputParser: LLM 응답(AIMessage 객체)에서 문자열 본문만 뽑아주는 파서
from langchain_core.output_parsers import StrOutputParser
# ChatPromptTemplate: {변수} 자리를 가진 프롬프트 템플릿
from langchain_core.prompts import ChatPromptTemplate
# RunnablePassthrough: 입력을 그대로 통과시키는 더미 Runnable.
#                      체인 안에서 "이 자리에는 원본 입력을 그대로 넣어줘" 라고 표시할 때 사용.
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

ROOT = Path(__file__).parent
INDEX_DIR = ROOT / "faiss_index"   # ingest.py가 만들어 둔 인덱스 위치


def format_docs(docs: list[Document]) -> str:
    """검색된 청크 여러 개를 하나의 문자열로 합쳐 프롬프트에 넣기 좋게 만든다.

    각 청크 사이에 구분선(---)을 넣어 LLM이 청크 경계를 인식하도록 돕는다.
    """
    return "\n\n---\n\n".join(d.page_content for d in docs)


def build_chain():
    """RAG 체인을 조립해서 돌려준다.

    LangChain의 LCEL(LangChain Expression Language) 문법:
      runnable_a | runnable_b   # a의 출력이 b의 입력으로 들어감 (파이프)
    유닉스 파이프와 같은 개념이라고 생각하면 됨.
    """
    # 임베딩 모델: ingest.py에서 쓴 것과 반드시 같은 모델이어야 한다.
    # (다른 모델이면 벡터 공간이 달라서 검색이 엉뚱하게 됨)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 저장돼 있던 FAISS 인덱스를 디스크에서 로드.
    # allow_dangerous_deserialization=True: pickle 기반이라 경고가 뜨는데,
    # 본인이 만든 파일이라는 확인 차원. 외부에서 받은 파일이면 켜면 안 됨.
    vectorstore = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # Retriever: "질문 문자열 -> 관련 Document 리스트"로 변환해주는 Runnable.
    # k=3 -> 가장 유사한 청크 상위 3개만 가져온다.
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 프롬프트 템플릿. {context}와 {question} 자리에 값이 끼워진다.
    # "컨텍스트만 사용해서 답하라"고 명시 -> LLM이 모르는 내용 지어내는 걸 줄임(환각 방지).
    prompt = ChatPromptTemplate.from_template(
        "다음 컨텍스트만 사용해 한국어로 간결하게 답하세요. "
        "컨텍스트에 답이 없으면 '문서에서 찾을 수 없습니다'라고 답하세요.\n\n"
        "컨텍스트:\n{context}\n\n질문: {question}\n\n답변:"
    )

    # LLM. temperature=0 -> 같은 입력엔 같은 출력(재현성). 창의성보다는 정확성 우선.
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # ─────────────────────────────────────────────────────────────
    # 체인 조립 — 이 부분이 LCEL의 핵심.
    #
    # chain.invoke("질문") 했을 때 일어나는 일:
    #
    # 1) 입력 "질문" 이 dict 빌더에 들어가서 두 키를 동시에 채운다:
    #      - "context"  : retriever가 "질문"으로 검색 -> format_docs로 문자열화
    #      - "question" : RunnablePassthrough 가 "질문"을 그대로 통과
    #    => {"context": "...청크들...", "question": "질문"}
    #
    # 2) 그 dict가 prompt에 들어가 {context}, {question}을 치환 -> 완성된 프롬프트
    #
    # 3) 프롬프트가 llm에 들어가 AIMessage 객체 생성
    #
    # 4) StrOutputParser가 AIMessage에서 .content 문자열만 추출
    #
    # 단계 1의 dict 안에서 "retriever | format_docs" 도 자체적인 미니 체인이다.
    # ─────────────────────────────────────────────────────────────
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    # retriever도 같이 반환 -> main()에서 "어떤 청크가 검색됐나" 미리보기 출력에 사용
    return chain, retriever


def main() -> None:
    load_dotenv(ROOT / ".env")

    # ingest.py를 안 돌렸으면 인덱스가 없으니 안내하고 종료.
    if not INDEX_DIR.exists():
        print(f"인덱스 폴더가 없습니다: {INDEX_DIR}")
        print("먼저 `python ingest.py`를 실행해 인덱스를 만드세요.")
        return

    chain, retriever = build_chain()
    print("질문을 입력하세요. 빈 줄을 입력하면 종료됩니다.\n")

    # 간단한 REPL 루프: 사용자가 Ctrl+C 누르거나 빈 줄 입력할 때까지 반복.
    while True:
        try:
            question = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break

        # (디버깅용) 실제 어떤 청크가 검색되어 LLM에 들어가는지 보여준다.
        # 답변이 이상할 때 "검색이 잘못된 건지, LLM이 잘못 답한 건지" 구분하기 쉬움.
        retrieved = retriever.invoke(question)
        print(f"\n[검색된 청크 {len(retrieved)}개 미리보기]")
        for i, d in enumerate(retrieved, 1):
            preview = d.page_content.replace("\n", " ")[:120]
            print(f"  {i}. {preview}...")

        # 실제 답변 생성. 내부에서 다시 검색을 한 번 더 하는데,
        # 같은 질문/같은 인덱스라 위 retrieved와 동일한 결과가 컨텍스트로 들어간다.
        answer = chain.invoke(question)
        print(f"\nA> {answer}\n")


if __name__ == "__main__":
    main()
