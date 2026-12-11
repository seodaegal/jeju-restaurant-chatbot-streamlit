import sys
import os
# 레포 루트를 Python 모듈 경로에 추가
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from service.config import config, ROOT  # config.yaml에서 경로와 설정을 가져옴
import pandas as pd
import re

def filter_fixed_address_purpose(input_address, purpose_choice, data):
    """
    방문 지역과 방문 목적에 따라 레스토랑을 필터링하고 반환하는 함수.
    
    [Parameters]:
    input_address (str)- 사용자가 입력한 지역 정보 리스트 (예: ['제주시 애월읍','서귀포시 남원읍']).
    purpose_choice (str)- 사용자가 선택한 목적 (예: '선택 안함', '식사', '카페/디저트').
    df- 필터링 적용할 데이터프레임

    [Returns]:
    pd.DataFrame: 필터링된 레스토랑 정보가 포함된 DataFrame.
    """
    print(f'고정질문: {input_address}, {purpose_choice}')
    print(f'입력 데이터 : {data.head(1)}')

    # Step 1: 지역 기반 필터링 
    # 지역을 선택하지 않았을 경우 필터링 하지 않은 데이터를 변수에 넣고, 선택했을 경우 선택한 모든 지역을 필터링하여 변수에 넣음
    if input_address == []:
        print('지역 선택 안함')
        filtered_by_address = data
    else:
        filtered_by_address = data[data['address_map'].apply(lambda x: isinstance(x, str) and any(addr in x for addr in input_address))]
        print(f'지역 필터링 완료, 길이:{len(filtered_by_address)}')
        print(f'지역 필터링 결과: {filtered_by_address["address_map"].unique()}')
    
    # Step 2: 목적에 따른 필터링 (상관 없음, 식사, 카페/디저트)
    # config.yaml 의 경로는 레포 루트 기준이므로 ROOT 를 붙여 절대 경로로 읽는다.
    # 상대 경로 그대로 넘기면 레포 루트가 아닌 폴더에서 실행했을 때 여기서 깨진다.
    categorized_restaurants_df = pd.read_csv(
        os.path.join(ROOT, config['data']['categorized_data'])
    )
    
    if purpose_choice == '선택 안함':
        # 지역 필터링만 한 데이터를 저장하고 반환
        print('방문목적 선택 안함')
        return filtered_by_address
    
    # 선택된 목적에 따른 카테고리 필터링
    filtered_categories = categorized_restaurants_df[categorized_restaurants_df['purpose'] == purpose_choice]['category'].values[0]
    
    # 정규 표현식을 사용하여 쉼표로 구분된 카테고리 추출 (쉼표가 포함된 경우도 포함)
    category_list = re.findall(r"'([^']*)'", filtered_categories)
    category_list = [cat.strip() for cat in category_list]
    
    # 카테고리가 매칭되는지 확인하는 함수 (쉼표 포함된 문자열을 전체로 비교)
    def category_match(restaurant_categories, category_list):
        restaurant_category = restaurant_categories.lower().strip()
        return any(restaurant_category == cat.lower().strip() for cat in category_list)
    
    # 카테고리를 기준으로 필터링
    final_filtered_data = filtered_by_address[filtered_by_address['category'].apply(lambda x: category_match(x, category_list))]
    print(f'방문목적 필터링 완료, 길이: {len(final_filtered_data)}')  
    print(f'방문목적 필터링 결과: {final_filtered_data["category"].unique()}')
    print(f'지역 필터링 결과: {final_filtered_data["address_map"].unique()}')
    return final_filtered_data

def filter_fixed_datetime_members(date, time, members, user_input):
    """
    방문 요일, 시간, 인원수에 따라 faiss검색 시 다른 키워드가 추가되도록 하는 함수.

    [Parameters]:
    date - 방문 요일 (월요일~일요일, 선택 안함)
    time - 방문 시간대 (아침, 점심, 저녁, 밤, 선택 안함)
    members - 방문 인원 (혼자, 2명~4명이상, 선택 안함)

    [Returns]:
    prompt - 사용자가 입력한 질문에 방문요일, 시간, 인원수에 따라 다른 키워드를 추가한 문자열.
    """
    # LLM 에 넘길 질문: 요일·시간대·인원 맥락을 모두 붙인다.
    # 예전엔 질문 뒤에 공백 없이 붙여서 "따뜻한 국물목요일 점심"처럼 단어가 한 덩어리가 됐다.
    return " ".join(x for x in [user_input.strip(), date or "", time or "",
                                member_words(members, user_input)] if x)


# 인원수 → 리뷰 요약(text2)에 실제로 쓰인 표현.
# '예약 가능'(띄어 씀)은 데이터에 0번, '예약가능'(붙여 씀)은 2,296번 나온다. 토큰이 달라지므로 데이터 표기를 따른다.
# 혼자 방문은 '동행 대상: 혼자'(119곳)·'혼밥'(40곳)으로 적혀 있다.
_MEMBER_WORDS = {"4명 이상": "예약가능", "혼자": "혼자 혼밥"}

# 사이드바 인원과 질문이 어긋날 수 있다. 인원을 '혼자'로 둔 채 "부모님이랑 성산 쪽 흑돼지"라고
# 물으면 '혼자 혼밥'이 검색 질의와 LLM 질문 양쪽에 붙어, 부모님과 갈 사람에게 혼밥 맛집을
# 추천했다 (인용 30개 중 6개가 혼밥 리뷰, 후보 1위도 바뀜. 인원을 '선택 안함'으로 두면 0개).
#
# 자유 질문이 사이드바 선택보다 구체적이므로 질문을 우선한다. 인원 키워드 자체는 도움이 되므로
# (12/9 측정: nDCG@5 0.4667 → 0.4764) 없애지 않고, 질문과 어긋날 때만 붙이지 않는다.
_COMPANION = ("부모님", "부모", "엄마", "아빠", "어머니", "아버지", "가족", "아이", "애들",
              "친구", "동료", "연인", "여자친구", "남자친구", "아내", "남편", "신랑", "와이프",
              "둘이", "셋이", "모시고", "데리고", "같이", "함께")
_ALONE = ("혼자", "혼밥", "1인", "나홀로")


def member_words(members, user_input: str) -> str:
    """인원 고정 입력을 질의에 붙일 단어로 바꾼다. 질문과 어긋나면 빈 문자열.

    사이드바는 이전 질문의 선택이 남아 있을 수 있어서, 질문에 동행이 적혀 있으면 그쪽을 믿는다.
    """
    q = user_input or ""
    if members == "혼자" and any(w in q for w in _COMPANION):
        print(f"[고정질문] 인원 '혼자'인데 질문에 동행이 있어 인원 키워드를 붙이지 않는다")
        return ""
    if members == "4명 이상" and any(w in q for w in _ALONE):
        print(f"[고정질문] 인원 '4명 이상'인데 질문이 혼자라서 인원 키워드를 붙이지 않는다")
        return ""
    return _MEMBER_WORDS.get(members, "")


def build_search_query(members, user_input):
    """임베딩 검색에 쓸 질문. 인원 키워드만 붙이고 요일·시간대는 붙이지 않는다.

    리뷰 요약에 '목요일'은 0번, '점심'은 5번, '저녁'은 1번 나온다. 문서에 없는 단어를 질문 벡터에
    섞으면 검색 방향만 흐려진다. 요일·시간대는 LLM 에 filter_fixed_datetime_members 결과로 따로 전달한다.
    """
    return " ".join(x for x in [user_input.strip(), member_words(members, user_input)] if x)


def filter_fixed_address_purpose_text1(input_address, purpose_choice, data):
    """
    text1에서 방문 지역과 방문 목적에 따라 레스토랑을 필터링하고 반환하는 함수.
    
    [Parameters]:
    input_address (str)- 사용자가 입력한 지역 정보 리스트 (예: ['제주시 애월읍','서귀포시 남원읍']).
    purpose_choice (str)- 사용자가 선택한 목적 (예: '선택 안함', '식사', '카페/디저트').
    df- 필터링 적용할 데이터프레임

    [Returns]:
    pd.DataFrame: 필터링된 레스토랑 정보가 포함된 DataFrame.
    """
    print(f'고정질문: {input_address}, {purpose_choice}')
    print(f'입력 데이터 : {data.head(1)}')

    # Step 1: 지역 기반 필터링 
    # 지역을 선택하지 않았을 경우 필터링 하지 않은 데이터를 변수에 넣고, 선택했을 경우 선택한 모든 지역을 필터링하여 변수에 넣음
    if input_address == []:
        print('지역 선택 안함')
        filtered_df = data
    else:
        filtered_df = data[data['address_map'].apply(lambda x: isinstance(x, str) and any(addr in x for addr in input_address))]
        print(f'지역 필터링 완료, 길이:{len(filtered_df)}')
        print(f'지역 필터링 결과: {filtered_df["address_map"].unique()}')
    
    if purpose_choice != '선택 안함':
        filtered_df = filtered_df[filtered_df['목적'] == purpose_choice]
        print(f'목적 필터링 완료, 길이:{len(filtered_df)}')
        print(f'목적 필터링 결과: {filtered_df["목적"].unique()}')
    return filtered_df
