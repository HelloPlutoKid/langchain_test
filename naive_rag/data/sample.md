# RAG와 LangChain 기본 개념

## RAG란 무엇인가
RAG의 풀네임은 Retrieval-Augmented Generation이며, 한국어로는 검색 증강 생성이라고 부른다.
RAG는 대규모 언어 모델(LLM)이 답변을 생성하기 전에 외부 지식 베이스에서 관련 문서를 검색해 와서,
그 내용을 컨텍스트로 함께 제공함으로써 환각(hallucination)을 줄이고 최신 정보를 반영할 수 있게 하는 기법이다.

RAG 파이프라인은 일반적으로 다섯 단계로 구성된다.
1. 문서 로드 (Load): PDF, 웹 페이지, 마크다운 등에서 원본 텍스트를 가져온다.
2. 분할 (Split): 긴 문서를 작은 청크(chunk)로 나눈다. 일반적으로 500~1000자 단위가 많이 쓰인다.
3. 임베딩 (Embed): 각 청크를 고차원 벡터로 변환한다.
4. 저장 (Store): 벡터 데이터베이스에 인덱싱한다.
5. 검색 및 생성 (Retrieve & Generate): 질문을 임베딩해 유사한 청크를 찾고, LLM에 함께 전달해 답변을 생성한다.

## FAISS 소개
FAISS는 Facebook AI Research에서 개발한 벡터 유사도 검색 라이브러리이며, 정식 명칭은 Facebook AI Similarity Search이다.
대규모 벡터 데이터에서 빠른 근사 최근접 이웃(ANN) 검색을 제공하며, CPU와 GPU 모두를 지원한다.
LangChain에서는 `langchain_community.vectorstores.FAISS` 클래스를 통해 사용할 수 있다.

## LangChain과 LCEL
LangChain은 LLM 애플리케이션 개발을 위한 프레임워크로, 2022년 Harrison Chase가 시작한 오픈소스 프로젝트이다.
LCEL은 LangChain Expression Language의 약자로, 파이프 연산자(`|`)를 활용해 체인을 선언적으로 조합할 수 있게 해주는 문법이다.
LCEL로 구성된 체인은 비동기 실행, 스트리밍, 배치 처리를 자동으로 지원한다.

## 임베딩 모델
OpenAI의 임베딩 모델 중 `text-embedding-3-small`은 1536차원 벡터를 생성하며, 가격이 저렴해 프로토타입에 적합하다.
반면 `text-embedding-3-large`는 3072차원으로 더 높은 정확도를 제공하지만 비용도 그만큼 증가한다.

## Naive RAG의 한계
가장 단순한 형태의 Naive RAG는 단순한 유사도 검색에만 의존하므로 다음과 같은 한계가 있다.
- 질문이 모호하거나 다단계 추론이 필요할 때 적절한 청크를 찾지 못할 수 있다.
- 청크 경계가 의미 단위와 어긋날 경우 컨텍스트가 잘려 답변 품질이 떨어진다.
- 검색된 청크 간 충돌이 있을 때 LLM이 어느 쪽을 따를지 보장하지 못한다.

이를 개선하기 위해 재순위(rerank), 쿼리 재작성, 하이브리드 검색(BM25 + 벡터) 등의 기법이 사용된다.
