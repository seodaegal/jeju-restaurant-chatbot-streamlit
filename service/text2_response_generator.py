"""추천형 경로: 리뷰 속성 요약(text2) 임베딩 검색 → LLM 추천."""
import os
import re

import faiss
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from service.config import config, generate
from service.faiss_utils import embed_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EMB_CACHE = None
MAX_HISTORY = 6          # 대화 기록은 최근 3턴(질문+응답)만 넣는다

# ── 추천 근거로 인용할 리뷰 고르기 ──────────────────────────────────────────
# 지금까지 LLM 에 넘어가던 것은 text2(속성 요약)뿐이었다. 거기엔 "분위기: 편안함"처럼
# 라벨만 있고 손님이 쓴 문장이 없는데도 프롬프트는 "리뷰 내용에 근거해 설명해줘"라고 시켰다.
# 볼 수 없는 것을 근거로 대라고 시킨 셈이라, 추천 이유가 라벨을 말로 풀어쓴 것에 그쳤다.
# 원문 리뷰 129,742건은 데이터에 있는데 서비스 경로가 한 번도 읽지 않았다.
#
# all_reviews 형식: '2024.08.16.: 리뷰내용 | 2023.08.29.: 리뷰내용'
# 날짜 접두는 조각 54,809개 중 54,581개에 붙어 있다.
_DATE = re.compile(r"^\s*\d{4}\.\d{1,2}\.\d{1,2}\.?:?\s*")
QUOTE_MIN = 15           # 이보다 짧으면 근거가 못 된다 ("맛있어요", "굿")
QUOTE_CUT = 120          # 프롬프트에 넣을 때 자르는 길이 (리뷰 중앙값 53자, 최대 1,876자)
QUOTES_PER_PLACE = 2


def split_reviews(raw) -> list[str]:
    """all_reviews 를 리뷰 단위로 나누고 날짜 접두를 떼어낸다."""
    if not isinstance(raw, str):
        return []
    return [s for s in (_DATE.sub("", p).strip() for p in raw.split(" | "))
            if len(s) >= QUOTE_MIN]


def pick_quotes(question: str, frame, k: int = QUOTES_PER_PLACE) -> dict:
    """후보마다 질문에 가까운 리뷰를 k개 고른다. {후보 인덱스: [리뷰, ...]}

    유사도는 TF-IDF 문자 n-gram 코사인(강의 #2 벡터 공간 모델). 한국어는 띄어쓰기로 토큰이
    잘 안 잡혀 문자 n-gram 을 쓴다 (eval/retrievers.py 의 대조군 B 와 같은 설정).

    임베딩(#8)을 쓰지 않는 이유는 응답 속도다. 후보 15곳이면 리뷰가 수백 건이라 문장마다
    모델을 돌리면 응답이 몇 초 더 걸린다. 가게를 고르는 검색은 임베딩이 맡고(0.467),
    고른 가게 안에서 어느 문장을 인용할지만 TF-IDF 로 정한다.

    IDF 는 후보들의 리뷰만으로 계산한다. 그래야 '맛있어요'처럼 어디에나 나오는 말의 가중치가
    낮아지고, 질문에 걸리는 말('주차', '조용', '아이')이 높아진다. 요약문에는 거의 없던
    이런 표현이 원문에는 있다 (주차 27.7%, 아이 19.1%, 점심 17.1%, 혼자 14.3% 의 가게).
    """
    if "all_reviews" not in frame.columns or len(frame) == 0:
        return {}
    per_place = {i: split_reviews(r) for i, r in frame["all_reviews"].items()}
    corpus, owner = [], []
    for i, revs in per_place.items():
        corpus += revs
        owner += [i] * len(revs)
    if not corpus:
        return {}

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    sim = (vec.fit_transform(corpus) @ vec.transform([question]).T).toarray().ravel()
    owner = np.asarray(owner)

    out = {}
    for i in per_place:
        rows = np.flatnonzero(owner == i)
        if rows.size == 0:
            continue
        top = rows[np.argsort(-sim[rows])[:k]]
        out[i] = [corpus[r][:QUOTE_CUT] + ("…" if len(corpus[r]) > QUOTE_CUT else "")
                  for r in top]
    return out


def _embeddings() -> np.ndarray:
    """정규화된 임베딩을 한 번만 읽어 둔다.

    원본은 요청마다 .npy 를 다시 읽고 인덱스를 새로 만들었다. 21MB를 매번 읽는 셈이라 느리다.
    """
    global _EMB_CACHE
    if _EMB_CACHE is None:
        emb = np.load(os.path.join(ROOT, config["faiss"]["text2_embeddings"])).astype("float32")
        faiss.normalize_L2(emb)
        _EMB_CACHE = emb
    return _EMB_CACHE


def _history() -> list:
    """대화 기록은 사용자별로 따로 둔다.

    원본은 모듈 전역 리스트에 쌓았다. Streamlit 은 한 프로세스를 모든 접속자가 공유하므로
    다른 사람의 대화가 내 프롬프트에 섞여 들어가고, 기록이 무한히 늘어난다.
    """
    try:
        import streamlit as st
        return st.session_state.setdefault("multi_turn_context", [])
    except Exception:
        global _FALLBACK_HISTORY
        try:
            return _FALLBACK_HISTORY
        except NameError:
            _FALLBACK_HISTORY = []
            return _FALLBACK_HISTORY


def clean_text(text: str) -> str:
    text = re.sub(r"~~(.*?)~~", r"\1", text)
    text = re.sub(r"~(.*?)~", r"\1", text)
    text = re.sub(r'\*\*"(.*?)"\*\*', r'<b>"\1"</b>', text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    return text


def text2faiss(user_input, df, top_k=15, with_scores=False):
    """고정질문으로 걸러진 df 안에서 질의와 가까운 식당 상위 top_k 개.

    df 의 인덱스 라벨을 임베딩 행 번호로 쓰므로, 원본 데이터가 0..N-1 인덱스여야 한다
    (service/config.py 에서 reset_index 로 보장).
    with_scores=True 면 코사인 유사도를 `_sim` 열로 붙여 돌려준다(카드 데이터 재정렬용).
    """
    emb = _embeddings()
    rows = np.asarray(df.index.tolist(), dtype=int)
    if len(rows) == 0:
        return df.head(0)
    if rows.max() >= len(emb):
        raise IndexError("데이터 인덱스가 임베딩 행 수를 넘습니다. reset_index 여부를 확인하세요.")

    sub = np.ascontiguousarray(emb[rows])
    index = faiss.IndexFlatIP(sub.shape[1])      # 정규화돼 있으므로 내적 = 코사인
    index.add(sub)

    q = embed_text(user_input).reshape(1, -1).astype("float32")
    sims, idx = index.search(q, min(top_k, len(rows)))
    out = df.iloc[idx[0]]
    return out.assign(_sim=sims[0]) if with_scores else out


# 질문에 '맞춰 볼 조건'이 들어 있는가 — 지역·업종·메뉴·가게 특성 중 하나라도 있으면 있다고 본다.
# 목록 방식이라 빠지는 말이 있을 수 있는데, 못 잡으면 분위기로 3곳을 고르는 쪽으로 가므로
# 추천이 비는 일은 생기지 않는다.
_CONDITION = re.compile(
    "제주시|서귀포|애월|한림|한경|조천|구좌|성산|표선|남원|안덕|대정|우도|중문|함덕|월정|협재|"
    "읍|면|동네|시내|근처|"
    "맛집|식당|카페|술집|횟집|고깃집|빵집|베이커리|디저트|브런치|"
    "흑돼지|고기|해산물|회|물회|갈치|성게|전복|국수|고기국수|해장|한식|중식|일식|양식|분식|"
    "초밥|파스타|피자|치킨|햄버거|커피|차|빵|케이크|술|막걸리|맥주|와인|밥|"
    "주차|뷰|바다|오션|야경|노을|룸|예약|웨이팅|가성비|혼밥|포장|배달")


def _has_condition(text: str) -> bool:
    return bool(_CONDITION.search(text or ""))


def recommend_restaurant_from_subset(user_input, top_15_restaurants):
    """상위 후보를 LLM 에 넣어 3곳을 고르게 한다.

    후보는 리뷰 '유사도'로만 뽑혀서, 질문과 비슷하지만 평이 나쁜 곳도 섞인다
    (제주 식당 중 약 19%가 리뷰 요약의 종합 평가가 '불만족', 약 10%가 위생 '불결').
    후보에서 아예 빼면 조건에 맞는 곳이 사라질 수 있어, LLM 이 고를 때 피하도록 지시한다.

    """
    if len(top_15_restaurants) == 0:
        return "조건에 맞는 식당을 찾지 못했어요. 지역이나 조건을 조금 넓혀보시겠어요?"

    quotes = pick_quotes(user_input, top_15_restaurants)
    all_descriptions = "\n\n".join(
        f"{r['restaurant_name']} / {r['text2']} (영업 시간: {r['business_hours']})"
        + "".join(f'\n  리뷰: "{q}"' for q in quotes.get(i, []))
        for i, r in top_15_restaurants.iterrows()
    )
    # 리뷰가 붙은 후보가 있을 때만 규칙을 넣는다. 없는데 "리뷰를 인용해"라고 시키면
    # 속성 라벨을 리뷰처럼 지어낼 수 있다.
    #
    # 인용 후보는 TF-IDF 어휘 일치로 고른다(pick_quotes). 어휘는 맞춰도 감성은 못 본다 —
    # "조용한 곳" 질문에 '조용해야만하는 부담감 엄청남... 의자가 딱딱하고 불편함' 같은 불만
    # 리뷰가 '조용' 때문에 뽑힌 사례가 있었다. 리뷰 중 9.8%가 부정 표현을 담고 있어
    # 응답당 인용 30개 중 3개쯤이 이렇다. 감성 분류기를 따로 두지 않고 LLM 이 걸러내게 한다.
    quote_rule = (
        "각 식당 아래 '리뷰:'로 붙은 문장은 손님이 실제로 쓴 리뷰야. 추천 이유에 그중 한두 개를 "
        "따옴표로 그대로 따와서 근거로 보여줘. 붙어 있는 문장만 쓰고, 리뷰를 새로 지어내거나 "
        "고쳐 쓰지 마. 리뷰가 안 붙은 식당은 인용 없이 설명해줘. "
        "붙은 리뷰는 질문에 나온 낱말이 들어갔다는 이유로 고른 것이라 불만이 섞여 있을 수 있어. "
        "불만을 추천 근거로 쓰지 마. 그 식당에 붙은 리뷰가 다 불만이면 인용을 생략하고, "
        "불만 내용이 질문 조건과 어긋나면 그 식당은 추천에서 빼. "
    ) if quotes else ""
    # '기분이 안좋아' 처럼 기분만 적힌 질문에서 추천이 통째로 비는 일이 있었다.
    # 맞춰 볼 조건이 없는데 프롬프트에 "맞는 곳이 하나도 없으면 찾지 못했다고 답해라"는
    # 탈출구가 있어서, LLM 이 그쪽으로 빠져 빈손으로 답한 것이다. 문장을 덧붙여 말리는
    # 것으로는 안 돼서(탈출구가 그대로 남아 있으면 그쪽이 이긴다) 조건이 없는 질문에는
    # 탈출구를 아예 빼고 분위기로 고르게 한다. 상황을 말로 설명하면 추천해 주는 것이
    # 이 서비스의 핵심이라, 조건이 없다는 이유로 거절하면 안 된다.
    match_rule = (
        "단, 요청과 실제로 맞는 식당만 골라. 맞는 곳이 3곳보다 적으면 그 수만큼만 추천하고, "
        "하나도 없으면 억지로 고르지 말고 '요청하신 조건에 맞는 식당을 찾지 못했어요'라고 답한 뒤 "
        "조건을 바꿔보라고 짧게 안내해줘. "
        if _has_condition(user_input) else
        "질문에는 지역이나 메뉴 같은 조건 없이 기분과 상황만 적혀 있어. "
        "그 기분에 어울리는 분위기의 곳으로 반드시 3곳을 골라줘. "
        "조건이 없다는 이유로 추천을 거절하지 마. "
    )
    history = _history()
    conversation_history = "\n".join(history[-MAX_HISTORY:])

    # 이전 대화를 아무 표시 없이 프롬프트 맨 앞에 붙이면, 모델이 그 "질문: / 응답:" 형식을
    # 따라 해서 답 첫 줄에 "질문: ... 응답: ..." 이 그대로 나오는 일이 있었다. 구간을 묶고
    # 참고용이라고 밝힌다.
    history_block = (f"[이전 대화 — 참고용]\n{conversation_history}\n[이전 대화 끝]\n"
                     if conversation_history.strip() else "")

    messages = (
        f"{history_block}"
        "너는 사용자의 상황에 맞는 제주도 맛집을 추천하는 챗봇이야. "
        "답에는 '질문:' '응답:' 같은 말머리를 붙이지 말고 추천 내용만 써. "
        f"{all_descriptions}\n"
        f"위는 각 식당의 이름과 정보야. 사용자가 '{user_input}'이라고 요청했을 때, "
        "이 목록에 있는 식당만 검토해서 추천할 식당 3곳을 골라줘. "
        "각 식당을 추천하는 이유도 리뷰 내용에 근거해 설명해줘. 추천 식당은 서로 겹치지 않게 해줘. "
        # ↑ 예전에는 LLM 에 리뷰가 안 넘어가서 이 지시를 지킬 수 없었다. 이제 아래 quote_rule 과 함께
        #   실제 리뷰 문장이 후보 설명에 붙는다.
        "종합 평가가 '불만족'·'실망'이거나 위생 상태가 '불결', 서비스가 '최악'인 식당은 "
        "사용자가 따로 원하지 않는 한 추천하지 마. "
        f"{match_rule}"
        # 사이드바 고정 입력(요일·시간대·인원)이 질문 뒤에 붙어 들어온다. 둘이 어긋날 때가 있어
        # (인원 '혼자' + "부모님이랑 …") 코드에서 인원 모순은 걸러내지만(filter_fixed_inputs.
        # member_words), 걸러내지 못한 표현이 남을 수 있으니 LLM 에도 우선순위를 알려 둔다.
        "질문에 적힌 상황이 뒤에 붙은 조건과 어긋나면 질문에 적힌 쪽을 따라줘. 예를 들어 질문이 "
        "'부모님이랑'인데 혼자 가기 좋다는 내용이 근거로 붙어 있으면 그 근거는 쓰지 말고, "
        "그게 그 식당을 고른 유일한 이유였다면 다른 식당을 골라줘. "
        f"{quote_rule}"
    )

    try:
        response = generate(messages)
        if not response:
            return "추천에 필요한 정보가 부족해요. 다시 구체적으로 질문해주세요!"
        response = clean_text(response)
        history.append(f"질문: {user_input}")
        history.append(f"응답: {response}")
        del history[:-MAX_HISTORY]           # 기록이 무한히 늘지 않게 자른다
        return response
    except Exception as e:
        # API 오류(키·혼잡·한도)를 "정보 부족"으로 덮으면 원인을 알 수 없다. main.py 로 올린다.
        print(f"[recommend] {type(e).__name__}: {e}")
        raise
