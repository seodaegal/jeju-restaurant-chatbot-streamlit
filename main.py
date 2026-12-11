import streamlit as st
import time
import datetime
import re
import streamlit.components.v1 as components
import folium
from streamlit_folium import st_folium
import requests
import numpy as np
import pandas as pd
import json
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# service/ 의 로직을 가져온다 
from service.config import df, text2_df, config, mapbox_key


def _local_img(name: str) -> str:
    """assets/ 안의 이미지를 data URI 로 돌려준다.

    원본은 다른 사람 저장소(gina261)에서 매 rerun 마다 이미지를 받아왔다.
    그 저장소가 사라지거나 발표장 네트워크가 막히면 화면이 깨지므로 레포 안의 파일을 쓴다.
    """
    import base64
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", name)
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()
from service.sql_utils import convert_question_to_sql, execute_sql_query_on_df
from service.faiss_utils import load_faiss_index, embed_text
from service.user_input_detector import detect_emotion_and_context
from service.text1_response_generator import generate_response_with_faiss, generate_gemini_response_from_results
from service.text2_response_generator import text2faiss, recommend_restaurant_from_subset
from service.filter_fixed_inputs import filter_fixed_address_purpose, filter_fixed_datetime_members, filter_fixed_address_purpose_text1, build_search_query


# 브라우저 탭 제목·아이콘 (없으면 탭에 'main' 이라고만 보인다)
st.set_page_config(page_title="제주 맛집 추천 챗봇", page_icon="🍊")

@st.cache_resource
def load_text1_embeddings(path):
    """검색형 경로의 임베딩(29MB)을 한 번만 읽는다. 예전엔 질문할 때마다 다시 읽었다."""
    return np.load(path)


def _point_in_ring(x, y, ring):
    """ray casting: (x=경도, y=위도) 가 다각형 고리 안에 있는가"""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def region_at(geojson, lat, lng):
    """클릭 좌표가 들어 있는 지역의 adm_nm. 어느 지역에도 없으면(바다 등) None."""
    for f in geojson["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            # 바깥 고리 안이고 구멍(안쪽 고리) 밖이면 그 지역
            if _point_in_ring(lng, lat, poly[0]) and not any(_point_in_ring(lng, lat, h) for h in poly[1:]):
                return f["properties"]["adm_nm"]
    return None


def llm_error_message(e: Exception) -> str:
    """LLM 호출 실패를 사용자에게 보여줄 문구로 바꾼다. 키 값은 절대 넣지 않는다."""
    msg = str(e)
    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return "API 키가 올바르지 않아요. 터미널에서 GOOGLE_API_KEY 를 다시 설정한 뒤 앱을 다시 실행해주세요."
    if "GOOGLE_API_KEY" in msg:
        return "API 키가 설정되지 않았어요. 앱을 실행한 터미널에서 GOOGLE_API_KEY 를 설정해주세요."
    if "503" in msg or "UNAVAILABLE" in msg or "overloaded" in msg.lower():
        return "지금 AI 서버가 혼잡해요. 잠시 후 다시 질문해주세요."
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "API 사용량 한도를 넘었어요. 잠시 후 다시 시도하거나 다른 키를 사용해주세요."
    return "답변을 만드는 중 문제가 생겼어요. 잠시 후 다시 질문해주세요."


# 세션 상태에서 페이지 상태를 관리
if 'page' not in st.session_state:
    st.session_state.page = 'main'
    
# 챗봇 대화 기록 상태 관리
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# 페이지 이동 함수
def go_to_next_page():
    st.session_state.page = 'next_page'


# 고정질문 세 개가 환영 화면 아래에 전부 쌓여 있어서 본문이 화면 세 개 분량이었다.
# 스크롤로 찾아 내려가야 했고 어디까지 답했는지가 안 보였다. 환영 화면 다음에
# 1 → 2 → 3 을 한 번에 하나씩 보여준다.
#   0 환영 / 1 언제·누구와 / 2 방문 목적 / 3 어디로
STEP_LAST = 3
if 'step' not in st.session_state:
    st.session_state.step = 0


def go_step(n):
    """단계 이동. 0 이면 환영 화면으로 돌아간다."""
    st.session_state.step = max(0, min(STEP_LAST, n))


def kept(options, key, blank="선택 안함"):
    """단계를 오갈 때 고른 값이 풀리지 않게, 세션에 남은 값의 자리번호를 돌려준다.

    Streamlit 은 이번 실행에서 안 그려진 위젯의 자동 키를 버리므로, 2단계로 넘어갔다가
    1단계로 돌아오면 1단계 위젯이 처음 상태로 돌아가 있었다. 세션에 따로 담아 둔 값으로
    index= 를 채워 넣는다. 세션에는 '선택 안함'이 빈 문자열로 담겨 있어 되돌려 준다.
    """
    v = st.session_state.get(key, "")
    if v in ("", None):
        v = blank
    return options.index(v) if v in options else 0


def step_nav(prev_label="⇦ 이전", next_label="다음 ⇨"):
    """단계 아래 이전/다음 줄.

    상태를 클릭 뒤에 바꾸면 그 실행은 이미 끝난 뒤라 한 번 더 눌러야 넘어간다.
    on_click 은 다시 실행되기 전에 불리므로 한 번에 넘어간다 ('채팅 시작'과 같은 이유).
    """
    cur = st.session_state.step
    left, _, right = st.columns([1, 2, 1])
    with left:
        st.button(prev_label, on_click=go_step, args=(cur - 1,), key=f"prev{cur}")
    with right:
        st.button(next_label, on_click=go_step, args=(cur + 1,), key=f"next{cur}")
    
# 메인 페이지
if st.session_state.page == 'main':
    
    # CSS for changing the entire background color and styling the page
    st.markdown(
        """
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        /* 기본 마진과 패딩 제거 */
        body {
            margin: 0;
            padding: 0;
        }
        
        /* Streamlit 전체 페이지의 배경을 변경하기 위한 설정 */
        .stApp {
            background-color: #ffefcc;
            font-family: 'Pretendard', sans-serif; /* 폰트 적용 */
            color: black; /* 기본 텍스트 색상 */
            padding: 0; /* 추가적인 패딩 제거 */
        }
        
        /* 상단 여백 제거 */
        .block-container {
            padding-top: 0;
            padding-bottom: 0;
            padding-right: 0;
        }
        
        /* 상단 여백 제거를 위한 추가 설정 */
        .css-18e3th9 {
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            padding-right: 0 !important;
        }
        
        /* 다크모드 */
        .st-emotion-cache-h4xjwg {
            background: #ffffff;
        }
        .st-emotion-cache-kd13nv {
            background: url("data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iY3VycmVudENvbG9yIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNvbG9yPSIjMzEzMzNGIj48ZyBjbGlwLXBhdGg9InVybCgjY2xpcDBfM18yKSI+PHBhdGggZD0iTTE0LjcwMjYgNS41MjAzN0wxMC40NjEyIDUuMTM1NDJMOC44MDQ5NSAxLjA1NjhDOC41MDcwMSAwLjMxNDQgNy40OTA0NCAwLjMxNDQgNy4xOTI1MSAxLjA1NjhMNS41MzYyNCA1LjE0NDU5TDEuMzAzNTYgNS41MjAzN0MwLjUzMjM4NyA1LjU4NDUzIDAuMjE2OTA4IDYuNTkyNzMgMC44MDQwNSA3LjEyNDMxTDQuMDIwMTggMTAuMDM4OUwzLjA1NjIyIDE0LjM2NUMyLjg4MDk1IDE1LjE1MzIgMy42OTU5NCAxNS43NzY1IDQuMzYxOTUgMTUuMzU0OUw3Ljk5ODY5IDEzLjA2MzZMMTEuNjM1NSAxNS4zNjQxQzEyLjMwMTUgMTUuNzg1NyAxMy4xMTY1IDE1LjE2MjQgMTIuOTQxMiAxNC4zNzQyTDExLjk3NzMgMTAuMDM4OUwxNS4xOTM0IDcuMTI0MzFDMTUuNzgwNSA2LjU5MjczIDE1LjQ3MzggNS41ODQ1MyAxNC43MDI2IDUuNTIwMzdaTTcuOTk4NjkgMTEuMzQ5Nkw0LjcwMzcyIDEzLjQzMDFMNS41ODAwNSA5LjUwNzMxTDIuNjcwNjMgNi44Njc2OUw2LjUwODk2IDYuNTE5NEw3Ljk5ODY5IDIuODI1NzNMOS40OTcyNiA2LjUyODU3TDEzLjMzNTYgNi44NzY4N0wxMC40MjYxIDkuNTE2NUwxMS4zMDI1IDEzLjQzOTNMNy45OTg2OSAxMS4zNDk2WiI+PC9wYXRoPjwvZz48ZGVmcz48Y2xpcFBhdGggaWQ9ImNsaXAwXzNfMiI+PHJlY3Qgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2Ij48L3JlY3Q+PC9jbGlwUGF0aD48L2RlZnM+PC9zdmc+") center center / contain no-repeat;
        }
        .st-emotion-cache-105rmjc {
            background: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNiIgaGVpZ2h0PSIxNiIgdmlld0JveD0iMCAwIDE2IDE2IiBmaWxsPSJjdXJyZW50Q29sb3IiIGNvbG9yPSIjMzEzMzNGIj48ZyBjbGlwLXBhdGg9InVybCgjY2xpcDBfNzMwXzMxMjMpIj48cGF0aCBkPSJNMiAxMS42Mzk3VjEzLjY2NjRDMiAxMy44NTMgMi4xNDY2NyAxMy45OTk3IDIuMzMzMzMgMTMuOTk5N0g0LjM2QzQuNDQ2NjcgMTMuOTk5NyA0LjUzMzMzIDEzLjk2NjQgNC41OTMzMyAxMy44OTk3TDExLjg3MzMgNi42MjYzOEw5LjM3MzMzIDQuMTI2MzhMMi4xIDExLjM5OTdDMi4wMzMzMyAxMS40NjY0IDIgMTEuNTQ2NCAyIDExLjYzOTdaTTEzLjgwNjcgNC42OTMwNUMxNC4wNjY3IDQuNDMzMDUgMTQuMDY2NyA0LjAxMzA1IDEzLjgwNjcgMy43NTMwNUwxMi4yNDY3IDIuMTkzMDVDMTEuOTg2NyAxLjkzMzA1IDExLjU2NjcgMS45MzMwNSAxMS4zMDY3IDIuMTkzMDVMMTAuMDg2NyAzLjQxMzA1TDEyLjU4NjcgNS45MTMwNUwxMy44MDY3IDQuNjkzMDVWNC42OTMwNVoiPjwvcGF0aD48L2c+PGRlZnM+PGNsaXBQYXRoIGlkPSJjbGlwMF83MzBfMzEyMyI+PHJlY3Qgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2IiBmaWxsPSJ3aGl0ZSI+PC9yZWN0PjwvY2xpcFBhdGg+PC9kZWZzPjwvc3ZnPg==") center center / contain no-repeat;
        }
        .st-emotion-cache-q16mip {
            background: url("data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iY3VycmVudENvbG9yIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNvbG9yPSIjMzEzMzNGIj48cGF0aCBmaWxsLXJ1bGU9ImV2ZW5vZGQiIGNsaXAtcnVsZT0iZXZlbm9kZCIgZD0iTTguMDA2NjIgMC4zNTAwMDZDMy41NzkxNyAwLjM1MDAwNiAwIDMuODU1NCAwIDguMTkyMDZDMCAxMS42NTg2IDIuMjkzMjkgMTQuNTkyOSA1LjQ3NDcgMTUuNjMxNUM1Ljg3MjQ2IDE1LjcwOTUgNi4wMTgxNiAxNS40NjI3IDYuMDE4MTYgMTUuMjU1MUM2LjAxODE2IDE1LjA3MzMgNi4wMDUwNSAxNC40NTAxIDYuMDA1MDUgMTMuODAwOUMzLjc3NzggMTQuMjY4MyAzLjMxMzk5IDEyLjg2NiAzLjMxMzk5IDEyLjg2NkMyLjk1NjA2IDExLjk1NzIgMi40MjU3MiAxMS43MjM2IDIuNDI1NzIgMTEuNzIzNkMxLjY5Njc0IDExLjI0MzIgMi40Nzg4MiAxMS4yNDMyIDIuNDc4ODIgMTEuMjQzMkMzLjI4NzQ0IDExLjI5NTEgMy43MTE3NSAxMi4wNDgyIDMuNzExNzUgMTIuMDQ4MkM0LjQyNzQ1IDEzLjI0MjUgNS41ODA3NCAxMi45MDUxIDYuMDQ0NzEgMTIuNjk3M0M2LjExMDkyIDEyLjE5MDkgNi4zMjMxNSAxMS44NDA0IDYuNTQ4NSAxMS42NDU3QzQuNzcyMTEgMTEuNDYzOSAyLjkwMzEyIDEwLjc4ODggMi45MDMxMiA3Ljc3NjUxQzIuOTAzMTIgNi45MTk2IDMuMjIxMDcgNi4yMTg1MiAzLjcyNDg2IDUuNjczMjdDMy42NDUzOCA1LjQ3ODU2IDMuMzY2OTMgNC42NzM0NCAzLjgwNDUxIDMuNTk1ODRDMy44MDQ1MSAzLjU5NTg0IDQuNDgwNTUgMy4zODgwNyA2LjAwNDg4IDQuNDAwODFDNi42NTc1IDQuMjI5MTUgNy4zMzA1NCA0LjE0MTgzIDguMDA2NjIgNC4xNDEwOUM4LjY4MjY2IDQuMTQxMDkgOS4zNzE4MSA0LjIzMjA3IDEwLjAwODIgNC40MDA4MUMxMS41MzI3IDMuMzg4MDcgMTIuMjA4NyAzLjU5NTg0IDEyLjIwODcgMy41OTU4NEMxMi42NDYzIDQuNjczNDQgMTIuMzY3NyA1LjQ3ODU2IDEyLjI4ODIgNS42NzMyN0MxMi44MDUzIDYuMjE4NTIgMTMuMTEwMSA2LjkxOTYgMTMuMTEwMSA3Ljc3NjUxQzEzLjExMDEgMTAuNzg4OCAxMS4yNDExIDExLjQ1MDggOS40NTE0NiAxMS42NDU3QzkuNzQzMTggMTEuODkyMyA5Ljk5NDkyIDEyLjM1OTcgOS45OTQ5MiAxMy4wOTk4QzkuOTk0OTIgMTQuMTUxNCA5Ljk4MTgxIDE0Ljk5NTQgOS45ODE4MSAxNS4yNTVDOS45ODE4MSAxNS40NjI3IDEwLjEyNzcgMTUuNzA5NSAxMC41MjUzIDE1LjYzMTZDMTMuNzA2NyAxNC41OTI4IDE2IDExLjY1ODYgMTYgOC4xOTIwNkMxNi4wMTMxIDMuODU1NCAxMi40MjA4IDAuMzUwMDA2IDguMDA2NjIgMC4zNTAwMDZaIj48L3BhdGg+PC9zdmc+") center center / contain no-repeat;
        }
        
        iframe {
            width: 100% !important;
            height: 100% !important;
            min-height: 400px;
            border: none; /* 검은 테두리 없애기 */
        }

        /* ── 상단 로고 영역 ──────────────────────────────────────
           예전엔 가로로 긴 배너 이미지(4536×1722) 전체를 깔았다. 그 이미지는 대부분이 여백이라
           화면에 맞추면 귤이 작아졌고, 줄인 배너(1~3단계)에서는 이미지 아래쪽의 크림색 곡선이
           로고 밑에 의미 없는 칸처럼 붙어 보였다. 귤과 글자만 잘라낸 banner_logo.png 를 쓰고,
           곡선은 CSS 로 그린다. 위쪽 여백(padding-top)을 상단 바 높이보다 크게 두어
           오른쪽 위 메뉴(⋮) 줄에 로고가 가려지지 않게 한다. */
        .hero {
            position: relative;
            width: calc(100vw + 40px);
            margin-left: calc(-50vw + 50% - 20px);
            background-color: #ffffff;
            text-align: center;
            line-height: 0;
            padding: 84px 0 110px 0;     /* 아래 110px 중 60px 은 곡선 자리 */
        }
        .hero img {
            display: inline-block;
            height: clamp(220px, 36vh, 340px);
            width: auto;
        }
        /* 크림색 영역이 둥근 모서리로 올라오는 곡선 */
        .hero::after {
            content: "";
            position: absolute;
            left: 0; right: 0; bottom: 0;
            height: 60px;
            background-color: #ffefcc;
            border-radius: 60px 60px 0 0;
        }
        /* 1~3단계: 로고만 작게, 곡선 없이 */
        .hero.compact {
            padding: 68px 0 14px 0;
        }
        .hero.compact img {
            height: 130px;
        }
        .hero.compact::after {
            display: none;
        }
        /* '시작하기' 버튼은 안내 문구 아래 가운데에 */
        .st-key-start_btn [data-testid="stButton"] {
            justify-content: center !important;
            padding-right: 0 !important;
            margin: 36px 0 0 0 !important;
        }
        .st-key-start_btn [data-testid="stButton"] button {
            height: 46px !important;
            padding: 0 36px !important;
            border-radius: 23px !important;
            font-size: 1.05em;
        }
        .step-indicator {
            text-align: center;
            font-size: 0.95em;
            color: #9a6b3f;
            letter-spacing: 0.08em;
            margin: 18px 0 0 0;
        }
        /* 100vw 는 스크롤바 폭까지 계산이 섞여 배너 왼쪽 끝에 크림색 틈이 몇 px 보였다.
           배너를 양옆으로 조금 더 넓혀 화면 끝까지 덮고, 넘친 부분은 가로 스크롤 없이 잘라낸다. */
        [data-testid="stMain"] { overflow-x: hidden; }
        /* 첫 화면 상단 바는 배너와 같은 흰색으로 (크림색 띠가 배너 위에 떠 보였다) */
        header[data-testid="stHeader"] {
            background-color: #ffffff;
        }


        /* 배경 큰 글씨 */
        .centered-text {
            font-size: 1.2em;
            font-weight: 650;
            margin: 0px 0 40px 0; /* 위쪽에 0px, 아래쪽에 20px 마진 추가 */
            text-align: center; /* 텍스트 중앙 정렬 */
            color: black;
        }

        /* 배경 중간 글씨 */
        .centered-subtext {
            font-size: 1.0em;
            margin: 20px 0 20px 0; /* 위쪽과 아래쪽에 20px 마진 추가 */
            text-align: center; /* 텍스트 중앙 정렬 */
            color: black;
        }

        .centered-subtext.last {
            margin-top: -10px;
            margin-bottom: 0;   /* 예전 -20px 은 아래 박스와 붙이려던 값. 지금은 '시작하기' 버튼과 겹쳐서 0 */
        }
        
        .centered-subtext.first {
            margin-top: 0px;
            margin-bottom: 0px;
            
            position: relative;
            top: 30px;
            z-index: 1;
        }

        /* 박스 스타일 */
        .box {
            background-image: url(__IMG_BOX1__);
            background-size: 500px;
            background-position: center; /* 이미지 중앙 정렬 */
            background-repeat: no-repeat; /* 이미지 반복 방지 */
            padding: 50px 0 20px 0; /* 상단 50px 여백, 하단 20px */
            border-radius: 0px;
            margin: 50px 0 20px 0; /* 상단 50px 하단 20px 마진 추가 */
            color: white;
            display: flex;
            justify-content: center;
            align-items: flex-start; /* 텍스트를 박스 상단에서부터 정렬 */
            height: 250px; /* 박스 높이 설정 */
        }
        
        .box h3 {
            font-size: 1.2em;
            font-weight: 550;
            margin: 0;
            text-align: center;
            color: white;
            width: 100%;
            padding-top: 133px; /* 텍스트와 상단 간격 설정 */
            padding-left: 30px;
        }

        /* 새 박스 스타일 */
        .box-2 {
            background-image: url(__IMG_BOX2__);
            background-size: 500px;
            background-position: center;
            background-repeat: no-repeat;
            padding: 20px;
            border-radius: 0px;
            margin: 100px 0 20px 0; /* 상단에 80px, 하단에 20px 마진 추가 */
            color: white;
            display: flex;
            justify-content: center;
            align-items: flex-start;
            height: 100px;
            text-align: center;
        }
        
        .box-2 h3 {
            font-size: 1.2em;
            font-weight: 550;
            margin: 0;
            text-align: center;
            color: white;
            width: 100%;
            padding-top: 17px;
            padding-left: 40px
        }
        
        .box-2 h4 {
            font-size: 1.2em;
            font-weight: 550;
            margin: 0;
            text-align: center;
            color: white;
            width: 100%;
            padding-top: 17px;
            padding-left: 30px
        }

        /* 레이블 스타일 */
        .custom-label {
            color: black;
            font-family: 'Pretendard', sans-serif;
            font-weight: 400;
            font-size: 1em;
            margin-bottom: 8px;
        }
        
        /* ── 스크롤하면 차례로 나타나기 ─────────────────────────────
           CSS 스크롤 애니메이션(animation-timeline: view())을 지원하는 브라우저
           (Chrome·Edge·최신 Safari)에서만 동작하고, 지원하지 않으면 그냥 다 보인다. */
        @keyframes jeju-reveal {
            from { opacity: 0; transform: translateY(48px); }
            to   { opacity: 1; transform: none; }
        }
        @supports (animation-timeline: view()) {
            .centered-text, .centered-subtext, .box, .box-2,
            [data-testid="stHorizontalBlock"],
            [data-testid="stElementContainer"]:has(iframe),
            .box_whatIsSelected {
                animation: jeju-reveal linear both;
                animation-timeline: view();
                animation-range: entry 0% entry 90%;
            }
        }

        /* ── 입력 위젯 ──────────────────────────────────────────────
           Streamlit 1.5x 이후 selectbox · date_input 내부 구조가 바뀌어
           예전 선택자(div[data-baseweb="select"], .stDateInput div, input[type='text'])가
           맞지 않는다. 특히 input[type='text'] 가 selectbox 안의 입력칸까지 잡아
           회색 테두리 안에 흰 알약 모양이 겹쳐 보였고, .stDateInput div 투명 처리 때문에
           날짜 칸이 테두리 없는 글자로만 보여 선택할 수 없는 것처럼 보였다. */

        /* selectbox · date_input 의 바깥 상자: 흰 알약 모양 */
        [data-testid="stSelectbox"] [role="group"],
        [data-testid="stDateInput"] > div {
            background-color: white !important;
            border: none !important;
            border-radius: 25px !important;
            box-shadow: none !important;
            min-height: 50px;
            max-width: 250px;
            padding-left: 12px;
            align-items: center;
        }
        /* 바깥 상자 안쪽 요소는 배경 없이 */
        [data-testid="stSelectbox"] [role="group"] input,
        [data-testid="stDateInput"] > div * {
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: black !important;
        }
        [data-testid="stSelectbox"],
        [data-testid="stDateInput"] {
            margin-bottom: 12px;
        }

        .box_whatIsSelected {
            background-color: white;
            border-radius: 25px;
            height: 50px;
            width: 450px;
            display: flex;
            justify-content: center;
            align-items: center;
            margin: 0 auto;
            overflow-x: auto;
            white-space: nowrap;
            
            position: relative;
            top: 53px;
            z-index: 1;
        }
        
        /* 채팅 첫 입력 박스 */
        input.first {
            background-color: #ffffff;
            border: 2px solid #ffffff;
            border-radius: 15px;
            padding: 10px;
            width: 400px;
            height: 60px;
            font-size: 1em;
            color: #000;
            display: block;
            margin: 20px auto;
        }
        input.custom-input::placeholder {
            color: #888;
        }
        
        .region-label {
            font-weight: 200;
        }
        .region-names {
            font-weight: 400;
        }
        .text-bold {
            font-weight: 650;
        }
        .spacing-100px {
            margin-bottom: 100px;
        }.spacing-50px {
            margin-bottom: 50px;
        }
        
        
        /* 버튼 스타일 변경 */
        button[kind="secondary"] {
            background-color: #ff8015 !important;
            color: #ffffff;
            border: none;
            border-radius: 20px;
            height: 35px;
            min-height: 10px;
        }
        
        div [data-testid="stElementContainer"]:has(> [data-testid="stButton"]) {
            width: 100% !important;
        }
        div [data-testid="stButton"] button {
            width: auto !important;
            flex: 0 0 auto;
        }
        div [data-testid="stButton"] {
            display: flex;
            justify-content: flex-end;
            margin: 10px;
            padding-right: 70px;
        }
        
        
        /* 하단 채팅모양 */
        /* '채팅 시작' 줄은 화면 아래에 붙어 있게 한다. 지도에서 지역을 고른 뒤
           스크롤하지 않고 바로 누를 수 있다. */
        /* 컨테이너를 감싼 래퍼에 붙여야 한다(래퍼 높이가 컨테이너와 같아 컨테이너 자체는 움직일 공간이 없다) */
        div[data-testid="stLayoutWrapper"]:has(> .st-key-start_bar),
        div[data-testid="stElementContainer"]:has(> .st-key-start_bar) {
            position: sticky;
            bottom: 12px;
            z-index: 20;
        }
        .st-key-start_bar .box_chatshape {
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12);
        }
        .box_chatshape {
            background-color: white;
            border-radius: 25px;
            height: 50px;
            width: 700px;
            display: flex;
            justify-content: center;
            align-items: center;
            margin: 0 auto;
            padding-right: 80px;
            overflow-x: auto;
            white-space: nowrap;
            font-size: 0.9em;
            
            position: relative;
            top: 52px;
            z-index: 0;
        }
        
        
        </style>
        """.replace("__IMG_BOX1__", _local_img("box1.png"))
           .replace("__IMG_BOX2__", _local_img("box2.png")),
        unsafe_allow_html=True
    )

    # HTML for the full-width banner and the centered texts below it
    st.markdown(
        f"""
        <div class="hero{'' if st.session_state.step == 0 else ' compact'}">
            <img src="__IMG_LOGO__" alt="Welcome to JeJu">
        </div>
        """.replace("__IMG_LOGO__", _local_img("banner_logo.png")),
        unsafe_allow_html=True
    )

    if st.session_state.step == 0:
        st.markdown(
            """
            <div class="centered-text">
                반갑습니다. 오늘 어떤 하루를 보내고 계신가요?
            </div>
            <div class="centered-subtext">
                당신의 기분에 맞는 제주 맛집을 추천해드리겠습니다.
            </div>
            <div class="centered-subtext last">
                추천을 위해 몇 가지 질문에 답해주세요.
            </div>
            """,
            unsafe_allow_html=True
        )
        with st.container(key="start_btn"):
            st.button("시작하기 ⇨", on_click=go_step, args=(1,), key="go1")
    else:
        st.markdown(
            f'<div class="step-indicator">{st.session_state.step} / {STEP_LAST}</div>',
            unsafe_allow_html=True
        )


    if st.session_state.step == 1:
        # 날짜, 시간대, 인원수 선택 위젯을 한 행에 배치
        st.markdown(
            """
            <div class="box">
                <h3>1. 언제, 누구와 방문할 예정이신가요?</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        # 3개의 열을 생성하여 위젯을 한 행에 배치
        col1, col2, col3 = st.columns(3)

        # '선택 안함' 옵션을 추가한 selectbox를 사용하여 날짜 선택 유무 결정
        with col1:
            st.markdown("<div class='custom-label'>날짜를 선택해주세요.</div>", unsafe_allow_html=True)
            _date_opts = ["선택 안함", "날짜 선택"]
            date_option = st.selectbox(
                "방문 날짜 선택 여부", _date_opts,
                index=1 if st.session_state.get("selected_date") else 0,
                label_visibility="collapsed")

            # 선택한 옵션은 selected_date, 이를 요일로 변환해 selected_weekday에 저장
            if date_option == "날짜 선택":
                weekdays = ['월요일', '화요일', '수요일', '목요일', '금요일', '토요일', '일요일']
                # 방문 예정일이므로 지난 날짜는 고를 수 없게 한다
                _kept_date = st.session_state.get("selected_date")
                selected_date = st.date_input(
                    "방문 날짜", min_value=datetime.date.today(),
                    value=_kept_date if _kept_date else datetime.date.today(),
                    label_visibility="collapsed")
                st.session_state.selected_date = selected_date
                selected_weekday = weekdays[selected_date.weekday()]
            # 선택안함 시 빈칸으로 저장
            else:
                selected_weekday = None
                # 날짜를 골랐다가 '선택 안함'으로 되돌리면 이전 날짜가 남아 채팅에 쓰이던 문제
                st.session_state.selected_date = None
            st.session_state.selected_weekday = selected_weekday

        # 시간대 선택 및 저장, 선택 안함 시 빈칸
        with col2:
            st.markdown("<div class='custom-label'>시간대를 선택해주세요.</div>", unsafe_allow_html=True)
            _time_opts = ["선택 안함", "아침", "점심", "오후", "저녁", "밤"]
            time_slot = st.selectbox(
                "시간대", _time_opts,
                index=kept(_time_opts, "time_slot"),
                label_visibility="collapsed"
            )
            if time_slot == "선택 안함":
                time_slot = ""
            st.session_state.time_slot = time_slot

        # 인원수 선택 및 저장, 선택 안함 시 빈칸
        with col3:
            st.markdown("<div class='custom-label'>인원수를 선택해주세요.</div>", unsafe_allow_html=True)
            _member_opts = ["선택 안함", "혼자", "2명", "3명", "4명 이상"]
            members_num = st.selectbox(
                "인원수", _member_opts,
                index=kept(_member_opts, "members_num"),
                label_visibility="collapsed"
            )
            if members_num == "선택 안함":
                members_num = ""
            st.session_state.members_num = members_num

        st.markdown('<div class="spacing-50px"></div>', unsafe_allow_html=True)
        step_nav(prev_label="⇦ 처음으로")

    if st.session_state.step == 2:
        # 새 박스를 추가
        st.markdown(
            """
            <div class="box-2">
                <h3>2. 방문 목적이 무엇인가요?</h3>
            </div>
            """,
            unsafe_allow_html=True
        )


        # 방문목적 선택 및 저장, 선택 안함 시 빈칸 : 중앙에 selectbox를 배치
        col_center = st.columns([1, 1, 1])
        with col_center[1]:
            _purpose_opts = ["선택 안함", "식사", "카페/디저트"]
            visit_purpose = st.selectbox(
                "방문 목적", _purpose_opts,
                index=kept(_purpose_opts, "visit_purpose"),
                label_visibility="collapsed"
            )
            st.session_state.visit_purpose = visit_purpose

        st.markdown('<div class="spacing-50px"></div>', unsafe_allow_html=True)
        step_nav()

    if st.session_state.step == 3:
        st.markdown(
            """
            <div class="box-2">
                <h4>3. 어디로 가시나요?</h4>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <div class="centered-subtext first">
                두 개 이상의 지역을 선택하실 경우, 차례대로 클릭해주세요. 다시 클릭하면 선택이 풀립니다.
            </div>
            """,
            unsafe_allow_html=True
        )

        ####### 지도 구현 #######

        # 선택된 지역을 저장할 리스트 생성 (세션 상태에서 관리)
        if 'selected_regions' not in st.session_state:
            st.session_state.selected_regions = []
        
        # 선택된 지역 텍스트를 위한 placeholder 생성
        selected_region_text = st.empty()

        
        # 선택 초기화 버튼: 목록만 비운다. 마지막 클릭 기록(last_map_click)은 남겨 두어
        # 지도가 돌려주는 '마지막 클릭'이 다시 추가되지 않게 한다.
        # (예전엔 'reset' 표시를 넣고 두 칸을 잘라냈는데, 다른 위젯을 건드려 화면이 다시 그려지면
        #  지도가 여전히 마지막 클릭 지역을 돌려줘서 초기화한 지역이 되살아났다.
        #  그래서 초기화 후 마지막에 고른 지역 하나로만 추천되는 문제가 있었다.)
        if st.button("↺"):
            st.session_state.selected_regions = []
        
    
        # 제주도 중심 좌표
        jeju_center = [33.38, 126.6] # 기존 33.4996, 126.5312

        # mapbox_token = st.secrets["MAPBOX_API_KEY"]
        mapbox_token = mapbox_key

        # 커스텀 Mapbox 스타일 URL 적용
        mapbox_style = 'mapbox://styles/gina261/cm2f34dvz000g01pygoj0g41c'
        custom_style_url = f'https://api.mapbox.com/styles/v1/gina261/cm2f34dvz000g01pygoj0g41c/tiles/{{z}}/{{x}}/{{y}}?access_token={mapbox_token}'

        # Folium 지도 객체 생성
        jeju_map = folium.Map(
            location=jeju_center, 
            zoom_start=9.8,
            tiles=custom_style_url,
            attr='Mapbox',
            name='Mapbox Custom Style',
            dragging=False,
            zoom_control=False,
            scrollWheelZoom=False,
            doubleClickZoom=False
        )

        # geojson 은 레포 안에 있다. 외부에서 매번 받아오면 그 저장소가 사라지거나
        # 발표장 네트워크가 막혔을 때 지도가 통째로 깨진다.
        _geojson_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "assets", "jeju_edited.geojson")
        with open(_geojson_path, encoding="utf-8") as _f:
            geojson_data = json.load(_f)

        # Add GeoJSON data to the map with interactive features
        def on_click(feature):
            return {
                'fillColor': '#ff8015',
                'color': 'black',
                'weight': 2,
                'fillOpacity': 0.6,
                'highlight': True
            }

        # 선택된 지역 이름을 처리        
        def selected_region_format(region): # 제주특별자치도 서귀포시 남원읍
            region_parts = region.split(' ')
            if region_parts[0] == "제주특별자치도" and len(region_parts) >= 3:
                return region_parts[1] + " " + region_parts[2]
            else:
                return region
        
        def display_format(region): # 서귀포시 남원읍, 제주시 (제주특별자치도 북부)
            region_parts = region.split(' ')
            if len(region_parts) == 2:
                return region_parts[1]
            else:
                return region_parts[0]    

        # 바탕 지도(경계선)는 선택과 상관없이 항상 같게 그린다. 선택에 따라 지도 자체가 바뀌면
        # st_folium 이 지도를 통째로 다시 불러와 깜빡이고, 그 사이 클릭이 사라지기도 했다.
        geo_json = folium.GeoJson(
            geojson_data,
            name='jeju_districts',
            style_function=lambda feature: {'color': 'black', 'weight': 1, 'fillOpacity': 0},
            highlight_function=on_click,
            tooltip=folium.GeoJsonTooltip(
                fields=['adm_nm'],  # Ensure that 'adm_nm' is the field name for the region name
                aliases=['지역'],
                localize=True
            )
        ).add_to(jeju_map)

        # 선택된 지역만 주황색으로 칠한 층. 바탕 지도와 따로 넘기면(feature_group_to_add)
        # 지도를 다시 불러오지 않고 이 층만 바뀐다.
        selected_layer = folium.FeatureGroup(name="selected")
        _selected = [f for f in geojson_data["features"]
                     if selected_region_format(f["properties"]["adm_nm"]) in st.session_state.selected_regions]
        if _selected:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": _selected},
                style_function=lambda feature: {'color': 'black', 'weight': 2,
                                                'fillColor': '#ff8015', 'fillOpacity': 0.55},
            ).add_to(selected_layer)

        # Streamlit에서 지도 표시
        st_data = st_folium(jeju_map, width=800, height=400, key="jeju_map",
                            feature_group_to_add=selected_layer,
                            returned_objects=["last_clicked"])

        # 선택한 지역을 가져오기
        # 클릭한 좌표가 어느 지역 안에 있는지 직접 계산한다. 예전엔 '마지막으로 강조된 지역'
        # (last_active_drawing)을 썼는데, 바다처럼 지역 밖을 클릭해도 이전 지역 값이 그대로 남아 있어
        # 그 지역이 선택/해제되는 등 지도가 불안정했다.
        # 같은 클릭을 두 번 처리하지 않도록 좌표를 기억해 두고, 새 클릭일 때만 반영한다.
        # 이미 고른 지역을 다시 클릭하면 선택이 풀린다.
        clicked = (st_data or {}).get('last_clicked')
        if clicked:
            click = (clicked.get('lat'), clicked.get('lng'))
            if click != st.session_state.get('last_map_click'):
                st.session_state.last_map_click = click
                region = region_at(geojson_data, click[0], click[1])
                if region:
                    region = selected_region_format(region)
                    if region in st.session_state.selected_regions:
                        st.session_state.selected_regions.remove(region)
                    else:
                        st.session_state.selected_regions.append(region)
                    st.rerun()      # 선택 표시와 지도 색을 바로 반영

        
        selected_regions_display = ", ".join([display_format(region) for region in st.session_state.selected_regions])

        # 선택된 지역 업데이트
        if selected_regions_display:
            selected_region_text.markdown(
                f"""
                <div class="box_whatIsSelected">
                    <span class="region-label">선택된 지역:&nbsp;</span> <span class="region-names">{selected_regions_display}</span>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            # 선택된 지역이 없을 때 텍스트 표시
            selected_region_text.markdown(
                """
                <div class="box_whatIsSelected">
                    선택된 지역 없음
                </div>
                """,
                unsafe_allow_html=True
            )
        
        # '이전'은 아래 '채팅 시작' 줄(sticky) 안에 두면 그 줄의 배치를 흐뜨리므로 지도 밑에 둔다.
        _back, _ = st.columns([1, 3])
        with _back:
            st.button("⇦ 이전", on_click=go_step, args=(2,), key="prev3")

        st.markdown('<div class="spacing-50px"></div>', unsafe_allow_html=True)

        # 안내 문구와 버튼을 한 컨테이너로 묶어 화면 아래에 붙인다(CSS .st-key-start_bar)
        with st.container(key="start_bar"):
            st.markdown(
                """
                <div class="box_chatshape">
                    감사합니다! 이제&nbsp<span class="text-bold">제주의 멋진 곳</span>을 추천해드리겠습니다☺️ 오른쪽 버튼을 눌러주세요&nbsp→
                </div>
                """,
                unsafe_allow_html=True
            )
            # 클릭 후에 페이지 값을 바꾸면 이번 실행은 이미 끝난 뒤라 한 번 더 눌러야 넘어갔다.
            # on_click 은 다시 실행되기 전에 불리므로 한 번에 넘어간다.
            st.button("채팅 시작", on_click=go_to_next_page)
        
        st.markdown('<div class="spacing-50px"></div>', unsafe_allow_html=True)



####### 두 번째 페이지 #######

# 변수 : selected_date, time_slot, members_num, visit_purpose, selected_regions(리스트) 
# -time_slot : "선택 안함", "아침", "점심", "오후", "저녁", "밤"
# -members_num : "선택 안함", "혼자", "2명", "3명", "4명 이상"
# -visit_purpose : "선택안함", "식사" "카페/디저트"
# -prompt : 사용자 input


elif st.session_state.page == 'next_page':
    
    # GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    
    # 프로필 이미지 설정
    assistant_avatar = _local_img("chatbot_assistant.png")
    user_avatar = _local_img("chatbot_user.png")
    
    # 기본 배경 설정
    st.markdown(
        """
        <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');
        
        /* Streamlit 전체 페이지의 배경을 변경하기 위한 설정 */
        .stApp {
            background-color: #ffefcc;
            font-family: 'Pretendard', sans-serif;
            color: black !important; /* 기본 텍스트 색상 */
        }
        /* 다크모드 상단바 */
        .st-emotion-cache-h4xjwg {
            background: #ffffff;
        }
        .st-emotion-cache-kd13nv {
            background: url("data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iY3VycmVudENvbG9yIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNvbG9yPSIjMzEzMzNGIj48ZyBjbGlwLXBhdGg9InVybCgjY2xpcDBfM18yKSI+PHBhdGggZD0iTTE0LjcwMjYgNS41MjAzN0wxMC40NjEyIDUuMTM1NDJMOC44MDQ5NSAxLjA1NjhDOC41MDcwMSAwLjMxNDQgNy40OTA0NCAwLjMxNDQgNy4xOTI1MSAxLjA1NjhMNS41MzYyNCA1LjE0NDU5TDEuMzAzNTYgNS41MjAzN0MwLjUzMjM4NyA1LjU4NDUzIDAuMjE2OTA4IDYuNTkyNzMgMC44MDQwNSA3LjEyNDMxTDQuMDIwMTggMTAuMDM4OUwzLjA1NjIyIDE0LjM2NUMyLjg4MDk1IDE1LjE1MzIgMy42OTU5NCAxNS43NzY1IDQuMzYxOTUgMTUuMzU0OUw3Ljk5ODY5IDEzLjA2MzZMMTEuNjM1NSAxNS4zNjQxQzEyLjMwMTUgMTUuNzg1NyAxMy4xMTY1IDE1LjE2MjQgMTIuOTQxMiAxNC4zNzQyTDExLjk3NzMgMTAuMDM4OUwxNS4xOTM0IDcuMTI0MzFDMTUuNzgwNSA2LjU5MjczIDE1LjQ3MzggNS41ODQ1MyAxNC43MDI2IDUuNTIwMzdaTTcuOTk4NjkgMTEuMzQ5Nkw0LjcwMzcyIDEzLjQzMDFMNS41ODAwNSA5LjUwNzMxTDIuNjcwNjMgNi44Njc2OUw2LjUwODk2IDYuNTE5NEw3Ljk5ODY5IDIuODI1NzNMOS40OTcyNiA2LjUyODU3TDEzLjMzNTYgNi44NzY4N0wxMC40MjYxIDkuNTE2NUwxMS4zMDI1IDEzLjQzOTNMNy45OTg2OSAxMS4zNDk2WiI+PC9wYXRoPjwvZz48ZGVmcz48Y2xpcFBhdGggaWQ9ImNsaXAwXzNfMiI+PHJlY3Qgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2Ij48L3JlY3Q+PC9jbGlwUGF0aD48L2RlZnM+PC9zdmc+") center center / contain no-repeat;
        }
        .st-emotion-cache-105rmjc {
            background: url("data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNiIgaGVpZ2h0PSIxNiIgdmlld0JveD0iMCAwIDE2IDE2IiBmaWxsPSJjdXJyZW50Q29sb3IiIGNvbG9yPSIjMzEzMzNGIj48ZyBjbGlwLXBhdGg9InVybCgjY2xpcDBfNzMwXzMxMjMpIj48cGF0aCBkPSJNMiAxMS42Mzk3VjEzLjY2NjRDMiAxMy44NTMgMi4xNDY2NyAxMy45OTk3IDIuMzMzMzMgMTMuOTk5N0g0LjM2QzQuNDQ2NjcgMTMuOTk5NyA0LjUzMzMzIDEzLjk2NjQgNC41OTMzMyAxMy44OTk3TDExLjg3MzMgNi42MjYzOEw5LjM3MzMzIDQuMTI2MzhMMi4xIDExLjM5OTdDMi4wMzMzMyAxMS40NjY0IDIgMTEuNTQ2NCAyIDExLjYzOTdaTTEzLjgwNjcgNC42OTMwNUMxNC4wNjY3IDQuNDMzMDUgMTQuMDY2NyA0LjAxMzA1IDEzLjgwNjcgMy43NTMwNUwxMi4yNDY3IDIuMTkzMDVDMTEuOTg2NyAxLjkzMzA1IDExLjU2NjcgMS45MzMwNSAxMS4zMDY3IDIuMTkzMDVMMTAuMDg2NyAzLjQxMzA1TDEyLjU4NjcgNS45MTMwNUwxMy44MDY3IDQuNjkzMDVWNC42OTMwNVoiPjwvcGF0aD48L2c+PGRlZnM+PGNsaXBQYXRoIGlkPSJjbGlwMF83MzBfMzEyMyI+PHJlY3Qgd2lkdGg9IjE2IiBoZWlnaHQ9IjE2IiBmaWxsPSJ3aGl0ZSI+PC9yZWN0PjwvY2xpcFBhdGg+PC9kZWZzPjwvc3ZnPg==") center center / contain no-repeat;
        }
        .st-emotion-cache-q16mip {
            background: url("data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iY3VycmVudENvbG9yIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIGNvbG9yPSIjMzEzMzNGIj48cGF0aCBmaWxsLXJ1bGU9ImV2ZW5vZGQiIGNsaXAtcnVsZT0iZXZlbm9kZCIgZD0iTTguMDA2NjIgMC4zNTAwMDZDMy41NzkxNyAwLjM1MDAwNiAwIDMuODU1NCAwIDguMTkyMDZDMCAxMS42NTg2IDIuMjkzMjkgMTQuNTkyOSA1LjQ3NDcgMTUuNjMxNUM1Ljg3MjQ2IDE1LjcwOTUgNi4wMTgxNiAxNS40NjI3IDYuMDE4MTYgMTUuMjU1MUM2LjAxODE2IDE1LjA3MzMgNi4wMDUwNSAxNC40NTAxIDYuMDA1MDUgMTMuODAwOUMzLjc3NzggMTQuMjY4MyAzLjMxMzk5IDEyLjg2NiAzLjMxMzk5IDEyLjg2NkMyLjk1NjA2IDExLjk1NzIgMi40MjU3MiAxMS43MjM2IDIuNDI1NzIgMTEuNzIzNkMxLjY5Njc0IDExLjI0MzIgMi40Nzg4MiAxMS4yNDMyIDIuNDc4ODIgMTEuMjQzMkMzLjI4NzQ0IDExLjI5NTEgMy43MTE3NSAxMi4wNDgyIDMuNzExNzUgMTIuMDQ4MkM0LjQyNzQ1IDEzLjI0MjUgNS41ODA3NCAxMi45MDUxIDYuMDQ0NzEgMTIuNjk3M0M2LjExMDkyIDEyLjE5MDkgNi4zMjMxNSAxMS44NDA0IDYuNTQ4NSAxMS42NDU3QzQuNzcyMTEgMTEuNDYzOSAyLjkwMzEyIDEwLjc4ODggMi45MDMxMiA3Ljc3NjUxQzIuOTAzMTIgNi45MTk2IDMuMjIxMDcgNi4yMTg1MiAzLjcyNDg2IDUuNjczMjdDMy42NDUzOCA1LjQ3ODU2IDMuMzY2OTMgNC42NzM0NCAzLjgwNDUxIDMuNTk1ODRDMy44MDQ1MSAzLjU5NTg0IDQuNDgwNTUgMy4zODgwNyA2LjAwNDg4IDQuNDAwODFDNi42NTc1IDQuMjI5MTUgNy4zMzA1NCA0LjE0MTgzIDguMDA2NjIgNC4xNDEwOUM4LjY4MjY2IDQuMTQxMDkgOS4zNzE4MSA0LjIzMjA3IDEwLjAwODIgNC40MDA4MUMxMS41MzI3IDMuMzg4MDcgMTIuMjA4NyAzLjU5NTg0IDEyLjIwODcgMy41OTU4NEMxMi42NDYzIDQuNjczNDQgMTIuMzY3NyA1LjQ3ODU2IDEyLjI4ODIgNS42NzMyN0MxMi44MDUzIDYuMjE4NTIgMTMuMTEwMSA2LjkxOTYgMTMuMTEwMSA3Ljc3NjUxQzEzLjExMDEgMTAuNzg4OCAxMS4yNDExIDExLjQ1MDggOS40NTE0NiAxMS42NDU3QzkuNzQzMTggMTEuODkyMyA5Ljk5NDkyIDEyLjM1OTcgOS45OTQ5MiAxMy4wOTk4QzkuOTk0OTIgMTQuMTUxNCA5Ljk4MTgxIDE0Ljk5NTQgOS45ODE4MSAxNS4yNTVDOS45ODE4MSAxNS40NjI3IDEwLjEyNzcgMTUuNzA5NSAxMC41MjUzIDE1LjYzMTZDMTMuNzA2NyAxNC41OTI4IDE2IDExLjY1ODYgMTYgOC4xOTIwNkMxNi4wMTMxIDMuODU1NCAxMi40MjA4IDAuMzUwMDA2IDguMDA2NjIgMC4zNTAwMDZaIj48L3BhdGg+PC9zdmc+") center center / contain no-repeat;
        }
        
        /* 아바타 이미지 (둘 다) */
        div[data-testid="stChatMessage"] > img {
            width: 50px !important;
            height: 60px !important;
            object-fit: cover;  /* 이미지 비율 유지하면서 크기 조정 */
        }
        
        /* 사용자 메시지는 오른쪽에 (아바타도 오른쪽 끝)
           예전엔 img[alt="user avatar"] 로 찾았는데 지금 Streamlit 은 alt 가 비어 있어
           안 맞았다. 말풍선의 aria-label 로 사용자 메시지 줄을 찾는다. */
        div[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
            flex-direction: row-reverse;
        }
        div[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {
            flex: 0 1 auto;
            max-width: 75%;
            margin-left: auto !important;
        }
        
        div[data-testid="stChatMessage"] {
            display: flex;
            align-items: flex-end;
            background-color: #feefcc;
        }
        
        /* 메시지 내용 왼쪽에 배치 */
        div[data-testid="stChatMessage"] > div[data-testid="stChatMessageContent"] {
            order: 0;  /* 메시지를 왼쪽에 배치 - User만*/
            margin-right: 20px;  /* 아바타와 텍스트 사이 간격 */
            margin-left: 20px;
        }
        
        /* assistant 메시지 스타일 */
        div[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] {
            background-color: #ffffff;
            padding: 10px 20px;
            border-radius: 15px;
            width: auto;
            word-wrap: break-word;
            max-width: 100%;
            justify-contet: center;
            color: #000000;
        }
        
        /* User 메시지 스타일 */
        div[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {
            background-color: #ffddaf;
            padding: 10px 20px;
            border-radius: 15px;
            width: auto;
            word-wrap: break-word;
            display: 100%;
            justify-content: center;
            color: #000000;
        }
        
        
        /* 채팅 입력창 스타일 */
        /* 입력창 배경 */
        div [class="st-emotion-cache-128upt6 ea3mdgi6"] {
            background-color: #ffefcc !important;
        }
        div [class="st-emotion-cache-hzygls ea3mdgi6"] {
            background-color: #ffefcc !important;
        }        
        
        div [data-baseweb="base-input"] {
            font-family: 'Pretendard', sans-serif;
        }
        div [data-baseweb="textarea"] {
            background-color: #ffffff;
            border-color: #ffffff;
            border-radius: 30px;
            padding: 3px 15px;
        }
        textarea[data-testid="stChatInputTextArea"]{
            color: #000000;
            caret-color: #000000;
        }
        div [data-testid="stChatInput"] {
            background-color: #ffefcc;
        }
        /* 하단 입력창 띠 (예전 st-emotion-cache-* 클래스는 버전마다 바뀌어 안 맞는다) */
        div [data-testid="stBottom"],
        div [data-testid="stBottom"] > div,
        div [data-testid="stBottomBlockContainer"] {
            background-color: #ffefcc !important;
        }
        div [data-testid="stBottomBlockContainer"] {
            padding: 1rem 1rem 30px;
        }
        
        /* 뒤로가기 버튼 */
        button[kind="secondary"] {
            background-color: #feefcc !important;
            color: #f7a660;
            border: none;
            border-radius: 20px;
            height: 35px;
            min-height: 10px;
        }
        button[kind="secondary"]:hover {
            color: #ee8124;
        }
        div [data-testid="stButton"] button {
            width: auto !important;
        }
        div [data-testid="stButton"] {
            width: auto !important;
            position: fixed;
            top: 80px;
            left: 10px;
            margin: 10px;
            padding-right: 70px;
            z-index: 1000;
        }
        
        /* 사용자 선택 옵션 expander */
        div [data-testid="stExpander"] {
            position: fixed;
            top: 150px;
            left: 20px;
            width: 250px;
        }
        /* 고정 질문 칸은 화면 왼쪽(20~270px)에 떠 있다. 브라우저 폭이 좁아지면 가운데 정렬된
           채팅 영역이 왼쪽으로 와서 그 칸과 겹쳤다. 겹칠 폭에서는 채팅 영역을 칸 오른쪽으로 민다. */
        @media (max-width: 1320px) {
            [data-testid="stMainBlockContainer"],
            [data-testid="stBottomBlockContainer"] {
                margin-left: 290px !important;
                margin-right: 16px !important;
                max-width: calc(100vw - 320px) !important;
            }
        }
        .st-emotion-cache-1h9usn1 {
            border-style: none;
        }
        
        /* expander 스크롤 */
        div [data-testid="stExpanderDetails"] {
            height: 400px;
            overflow: scroll;
        }
        
        /* expander 글씨체1 */
        .expander-detail {
            font-size: 0.7em;
            font-weight: 100;
            font-family: 'Pretendard', sans-serif;
        }
        
        .expander-title {
            font-size: 0.9em;
            font-weight: 300;
            font-family: 'Pretendard', sans-serif;
        }
        
        /* expander 라벨 영역 없애기 */
        .st-emotion-cache-ue6h4q {
            min-height: 5px;
        }
        .st-emotion-cache-1qg05tj {
            min-height: 5px;
        }
        
        /* expander 옵션 선택바 */
        .st-emotion-cache-p5msec {
            width: 55%;
        }
        /* hover 색 */
        .st-emotion-cache-p5msec:hover {
            color: #ee8124;
        }
        .st-emotion-cache-p5msec:hover svg {
            fill: #ee8124;
        }
        
        .expander-border {
            position: fixed;
            top: 155px;
            left: 22px;
            width: 130px;
            height: 35px;
            background-color: #e5dcc9;
            border: none;
            border-radius: 10px;
            padding: 10px;
            box-sizing: border-box;
        }
        
        </style>
        """,
        unsafe_allow_html=True
    )
    
    # session_state 초기화
    if "messages" not in st.session_state.keys():
        st.session_state.messages = [{"role": "assistant", "content": "오늘의 기분이나 상황을 입력해주세요. 그에 맞는 제주의 멋진 곳을 추천해드립니다."}]
    
    
    # 채팅 화면 초기화 함수
    def clear_chat_history():
        st.session_state.messages = [{"role": "assistant", "content": "오늘의 기분이나 상황을 입력해주세요. 그에 맞는 제주의 멋진 곳을 추천해드립니다."}]
    
    # 채팅 화면 표시
    for message in st.session_state.messages:
        avatar = user_avatar if message["role"] == "user" else assistant_avatar
        with st.chat_message(message["role"], avatar=avatar):
            st.write(message["content"],unsafe_allow_html=True)
            if message.get("elapsed") is not None:
                st.caption(f"⏱ 응답 시간 {message['elapsed']:.1f}초")

 
    if prompt := st.chat_input("오늘의 기분이나 상황을 입력해주세요"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=user_avatar):
            st.write(prompt)
            
           
    # 사용자가 새로운 메시지를 입력한 후 응답 생성
    if st.session_state.messages[-1]["role"] != "assistant":
        # 답할 질문은 대화 기록의 마지막 사용자 메시지에서 가져온다.
        # chat_input 의 반환값(prompt)은 그 실행에서만 있어서, 답변을 만드는 도중 고정 질문을
        # 바꾸는 등으로 화면이 다시 그려지면 prompt 가 없어 답변이 실패했다.
        prompt = st.session_state.messages[-1]["content"]
        with st.chat_message("assistant", avatar=assistant_avatar):
            t_start = time.perf_counter()
            # show_time=True: 기다리는 동안 경과 시간(초)이 스피너 옆에 표시된다
            with st.spinner("답변을 찾고 있어요...", show_time=True):
                try:
                    # (Step 1) 1번, 2번 중 어느 질문인지 반환 [첫번째 gemini 호출]
                    which_csv = detect_emotion_and_context(prompt)
                    print("이 질문은" + which_csv)

                    # (Step 2) 2번 질문일 경우 (추천형 질문)
                    # 분류 결과 맨 앞의 숫자로 판단한다. "1", "1번", " 1\n..." 모두 처리하고,
                    # 숫자가 없으면 추천형(2)으로 보낸다. (int(which_csv[0]) 은 "이 질문은 2" 같은 답에서 멈췄다)
                    # 앞에 붙는 마크다운 기호(**1**, # 1, > 1, `1`)도 건너뛴다
                    m = re.match(r"[\s*#>`'\"]*([12])", which_csv)
                    route = int(m.group(1)) if m else 2
                    if route == 2:
                        # (2-1) 고정질문 (방문지역, 방문목적) 기준으로 필터링
                        fixed_filtered = filter_fixed_address_purpose(st.session_state.selected_regions, st.session_state.visit_purpose, text2_df)

                        # (2-2) 고정질문 (날짜, 시간, 인원수) 기준으로 사용자 질문 수정
                        weekdays = ['월요일', '화요일', '수요일', '목요일', '금요일', '토요일', '일요일']
                    
                        if st.session_state.selected_date == None:
                            st.session_state.selected_weekday = ""
                        else:
                            st.session_state.selected_weekday = weekdays[st.session_state.selected_date.weekday()]
                    
                        print(f'날짜,시간,인원수: {st.session_state.selected_weekday}, {st.session_state.time_slot}, {st.session_state.members_num}')
                        # 검색용 질문(인원 키워드만)과 LLM 용 질문(요일·시간대까지)을 나눈다
                        search_query = build_search_query(st.session_state.members_num, prompt)
                        prompt = filter_fixed_datetime_members(st.session_state.selected_weekday, st.session_state.time_slot, st.session_state.members_num, prompt)
                        print(f'검색 질문: {search_query} | LLM 질문: {prompt}')

                        # (2-3) FAISS 검색을 통해 유사도가 높은 15가지 레스토랑 추출
                        top_15 = text2faiss(search_query, fixed_filtered)
                        print(f'faiss 추출 개수: {len(top_15)}')
                        print(f'faiss 추천된 데이터 : {top_15["restaurant_name"]}')

                        # (2-4) gemini 호출을 통해 추출된 15개의 레스토랑 중 추천 [두번째 gemini 호출]
                        response = recommend_restaurant_from_subset(prompt, top_15)
                        print(response)

                    # (Step 3) 1번 질문일 경우 (검색형 질문)
                    else: 
                        # (3-1) 신한카드 데이터에 고정질문 (방문지역, 방문 목적 기준으로)
                        print(f'고정질문: {st.session_state.selected_regions, st.session_state.visit_purpose}')

                        if st.session_state.selected_regions == []:
                            filtered_df = df.copy()
                        else:
                            filtered_df = df[df['address_map'].apply(lambda x: isinstance(x, str) and any(addr in x for addr in st.session_state.selected_regions))]
                            print(f'지역 필터링 완료, 길이: {len(filtered_df)}')

                        if st.session_state.visit_purpose != '선택 안함':
                            filtered_df = filtered_df[filtered_df['목적'] == st.session_state.visit_purpose]


                        # (3-1) sql 쿼리 반환 [두번째 gemini 호출]
                        sql_query = convert_question_to_sql(which_csv)
                        print(f"Generated SQL Query: {sql_query}")
                        # (2-2) sql 쿼리 적용 및 결과 반환

                        sql_results = execute_sql_query_on_df(sql_query, filtered_df)

                        # (2-3) 반환된 데이터가 없을 시 faiss 적용, 있다면 그대로 gemini 호출 [세번째 gemini 호출]

                        if sql_results.empty:
                            print("SQL query failed or returned no results. Falling back to FAISS.")

                            # 위에서 이미 같은 조건으로 걸러둔 filtered_df 를 그대로 쓴다.
                            # 원래는 filter_fixed_address_purpose_text1(..., df) 로 전체 데이터에
                            # 똑같은 필터를 다시 걸었다. 결과는 같지만 9,390행을 두 번 훑는 셈이고,
                            # 두 경로의 조건이 어긋나면 조용히 다른 결과가 나온다.
                            embeddings_path = os.path.join(
                                os.path.dirname(os.path.abspath(__file__)),
                                config['faiss']['embeddings_path'])
                            embeddings = load_text1_embeddings(embeddings_path)
                            response = generate_response_with_faiss(prompt, filtered_df, embeddings, embed_text)
                            print(response)
                        else:
                            response = generate_gemini_response_from_results(sql_results, prompt)
                            print(response)
                except Exception as e:
                    # API 키 오류·서버 혼잡(503)·사용량 초과(429) 등으로 LLM 호출이 실패하면
                    # 빨간 오류 화면(트레이스백) 대신 안내 문구를 보여주고, 자세한 내용은 터미널에 남긴다.
                    print(f"[error] {type(e).__name__}: {e}")
                    response = llm_error_message(e)

                placeholder = st.empty()
                full_response = ''
                
                # 만약 response가 GenerateContentResponse 객체라면, 문자열로 변환하여 사용합니다.
                if isinstance(response, str):
                    full_response = response
                else:
                    full_response = response.text # response 객체에서 텍스트 부분 추출
                
                placeholder.markdown(full_response,unsafe_allow_html=True)
            elapsed = time.perf_counter() - t_start
            st.caption(f"⏱ 응답 시간 {elapsed:.1f}초")
            print(f"응답 시간: {elapsed:.1f}초")
        message = {"role": "assistant", "content": full_response, "elapsed": elapsed}
        st.session_state.messages.append(message)
        

    # 뒤로가기 버튼 클릭 시 초기화 함수
    def go_to_previous():
        st.session_state.step = 0
        # 메인 페이지로 이동
        st.session_state.page = 'main'
        st.session_state.selected_regions = []
        st.session_state.selected_date = None
        st.session_state.messages = [{"role": "assistant", "content": "오늘의 기분이나 상황을 입력해주세요. 그에 맞는 제주의 멋진 곳을 추천해드립니다."}]  # 채팅 기록 초기화
        # LLM 에 넣는 이전 대화도 지운다. 화면만 지우고 이걸 남겨두면
        # 새로 시작한 대화에 지난 질문·답변이 섞여 들어갔다.
        st.session_state.multi_turn_context = []

    # 뒤로가기 버튼 생성
    st.button("⇦ 뒤로", on_click=go_to_previous)



    ####### 옵션 수정 expander 생성 #######
    st.markdown(
        """
        <div class="expander-border">
        
        </div>
        """,
        unsafe_allow_html=True
    )
    
    with st.expander("⚙️ &nbsp;&nbsp;고정 질문", expanded=False):
        st.markdown(
            """
            <div class="expander-detail">
                선택한 옵션을 확인하거나 수정할 수 있습니다.
            </div>
        
            <div class="expander-title">
                날짜
            </div>
            """,
            unsafe_allow_html=True
        )
        
        if 'selected_date' not in st.session_state:
            st.session_state.selected_date = None
        if st.session_state.selected_date != None:
            date_option = st.selectbox(
                "날짜 선택 여부",
                ["선택 안함", "날짜 선택"],
                index=1,
                label_visibility="collapsed"
            )
        else:
            date_option = st.selectbox(
                "날짜 선택 여부",
                ["선택 안함", "날짜 선택"],
                index=0,
                label_visibility="collapsed"
            )
        if date_option == "날짜 선택":
            # 값이 None 이면 날짜 칸이 비어 None 을 돌려주고, 그러면 다음 실행에서
            # 위 selectbox 가 '선택 안함'으로 돌아가 버린다. 비어 있으면 오늘 날짜로 시작한다.
            import datetime
            st.session_state.selected_date = st.date_input(
                "방문 날짜",
                st.session_state.selected_date or datetime.date.today(),
                label_visibility="collapsed"
            )
        else:
            st.session_state.selected_date = None
            
            
        st.markdown(
            """
            <div class="expander-title">
                시간대
            </div>
            """,
            unsafe_allow_html=True
        )
        # 시간대 확인 및 수정
        if st.session_state.time_slot == "":
            st.session_state.time_slot = "선택 안함"

        time_slot = st.selectbox(
            "시간대",
            ("선택 안함", "아침", "점심", "오후", "저녁", "밤"),
            index=["선택 안함", "아침", "점심", "오후", "저녁", "밤"].index(st.session_state.time_slot),
            label_visibility="collapsed"
        )
        if time_slot == "선택 안함":
            time_slot = ""
        st.session_state.time_slot = time_slot
        
        
        st.markdown(
            """
            <div class="expander-title">
                인원수
            </div>
            """,
            unsafe_allow_html=True
        )
        # 인원수 확인 및 수정
        if st.session_state.members_num == "":
            st.session_state.members_num = "선택 안함"
        
        members_num = st.selectbox(
            "인원수",
            ("선택 안함", "혼자", "2명", "3명", "4명 이상"),
            index=["선택 안함", "혼자", "2명", "3명", "4명 이상"].index(st.session_state.members_num),
            label_visibility="collapsed"
        )
        if members_num == "선택 안함":
            members_num = ""
        st.session_state.members_num = members_num
        
        st.markdown(
            """
            <div class="expander-title">
                방문 목적
            </div>
            """,
            unsafe_allow_html=True
        )
        # 방문 목적 확인 및 수정
        if st.session_state.visit_purpose == "":
            st.session_state.visit_purpose = "선택 안함"
            
        st.session_state.visit_purpose = st.selectbox(
            "방문 목적",
            ("선택 안함", "식사", "카페/디저트"),
            index=["선택 안함", "식사", "카페/디저트"].index(st.session_state.visit_purpose),
            label_visibility="collapsed"
        )
        
        
        st.markdown(
            """
            <div class="expander-title">
                지역
            </div>
            """,
            unsafe_allow_html=True
        )
        # 지역 확인 및 수정
        regions_list = ["서귀포시 (제주특별자치도 남부)", "서귀포시 남원읍", "서귀포시 대정읍", "서귀포시 성산읍", "서귀포시 안덕면", "서귀포시 표선면", "제주시 (제주특별자치도 북부)", "제주시 구좌읍", "제주시 애월읍", "제주시 우도면", "제주시 조천읍", "제주시 추자면", "제주시 한경면", "제주시 한림읍"]
        tmp_selected = st.multiselect(
            "지역",
            regions_list,
            # 목록에 없는 값이 기본값에 있으면 Streamlit 이 오류로 멈춘다 (예: 지도에서 고른 추자면)
            default=[r for r in st.session_state.selected_regions if r in regions_list],
            label_visibility="collapsed"
        )
        
        st.session_state.selected_regions = tmp_selected
