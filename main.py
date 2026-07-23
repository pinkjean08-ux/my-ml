# -*- coding: utf-8 -*-
"""
서울 기온 예측기
------------------
1907년부터 이어진 서울의 일별 기온 데이터를 가지고
'연도가 지나면 평균기온이 어떻게 변해왔는가'를 아주 단순한
직선(선형회귀)으로 배워보는 앱이에요.

너무 어렵게 생각하지 않아도 괜찮아요 :)
아래 순서대로 코드를 읽으면 전체 흐름이 보여요.
  1) 데이터를 인터넷에서 불러온다
  2) 날짜에서 연도만 뽑아서, 연도별 평균기온을 계산한다
  3) 관측이 부실한 해(첫 해, 데이터가 크게 비는 해)와
     아직 끝나지 않은 올해는 학습에서 뺀다
  4) 선형회귀로 '연도 → 평균기온' 직선을 하나 찾는다
  5) 화면에 예쁘게 보여준다
"""

import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---------------------------------------------------------
# 0. 화면 기본 설정
# ---------------------------------------------------------
st.set_page_config(
    page_title="서울 기온 예측기",
    page_icon="🌤️",
    layout="centered",
)

DATA_URL = "https://raw.githubusercontent.com/greatsong/modudata/main/data/seoul.csv"

# 한 해가 '충분히 관측된 해'라고 인정해줄 최소 관측일 수예요.
# 보통 1년은 365일(윤년은 366일)인데, 그 중 350일 넘게 기록이 있으면
# 평균을 믿을 만하다고 보고, 그보다 적으면(예: 데이터가 시작된 첫 해,
# 전쟁으로 관측이 끊긴 해 등) 평균이 왜곡될 수 있어서 학습에서 제외해요.
MIN_DAYS_FOR_FULL_YEAR = 350


# ---------------------------------------------------------
# 1. 데이터 불러오기 (인터넷에서 CSV를 읽어와요)
# ---------------------------------------------------------
@st.cache_data(show_spinner="서울의 100년이 넘는 기온 데이터를 불러오는 중이에요...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_URL, encoding="utf-8")
    # 날짜 문자열을 진짜 '날짜' 타입으로 바꿔줘요.
    df["날짜"] = pd.to_datetime(df["날짜"])
    # 날짜에서 '연도'만 뽑아서 새로운 열로 만들어요.
    df["연도"] = df["날짜"].dt.year
    return df


@st.cache_data(show_spinner=False)
def build_yearly_summary(df: pd.DataFrame):
    """연도별로 평균기온과 관측일 수를 계산하고,
    학습에 쓸 수 있는 '믿을 만한 해'만 따로 골라줘요."""

    yearly = (
        df.groupby("연도")["평균기온"]
        .agg(연평균기온="mean", 관측일수="count")
        .reset_index()
    )

    this_year = datetime.date.today().year

    # 학습에서 제외할 조건 두 가지:
    #  ① 아직 12월 31일이 지나지 않은 올해 (진행 중이라 평균이 낮게/높게 왜곡됨)
    #  ② 관측일수가 기준(MIN_DAYS_FOR_FULL_YEAR)보다 적은 해
    #     (데이터 시작 첫 해, 전쟁 등으로 기록이 크게 빠진 해)
    yearly["학습제외_올해진행중"] = yearly["연도"] == this_year
    yearly["학습제외_관측부족"] = yearly["관측일수"] < MIN_DAYS_FOR_FULL_YEAR
    yearly["학습에_포함"] = ~(
        yearly["학습제외_올해진행중"] | yearly["학습제외_관측부족"]
    )

    return yearly, this_year


# ---------------------------------------------------------
# 2. 선형회귀 학습
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def train_model(yearly: pd.DataFrame):
    train_df = yearly[yearly["학습에_포함"]].sort_values("연도")

    X = train_df[["연도"]].values  # 2차원 배열 형태로 넣어줘야 해요 (sklearn 규칙)
    y = train_df["연평균기온"].values

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    return model, train_df, r2


def predict_temperature(model: LinearRegression, year: int) -> float:
    return float(model.predict(np.array([[year]]))[0])


# ---------------------------------------------------------
# 3. 화면 그리기
# ---------------------------------------------------------
def main():
    st.title("🌤️ 서울 기온 예측기")
    st.write(
        "1907년부터 지금까지, 서울의 매일 기온 기록을 가지고 "
        "**연도가 흐르면서 서울의 평균기온이 어떻게 변해왔는지** 살펴보는 앱이에요. "
        "슬라이더로 연도를 골라보면, 그 해의 예상 평균기온을 바로 보여드릴게요."
    )

    df = load_data()
    yearly, this_year = build_yearly_summary(df)
    model, train_df, r2 = train_model(yearly)

    train_year_min = int(train_df["연도"].min())
    train_year_max = int(train_df["연도"].max())
    excluded = yearly[~yearly["학습에_포함"]].sort_values("연도")

    # --- R² 카드 ---
    st.markdown("### 📊 이 예측, 얼마나 믿을 수 있을까요?")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric(label="결정계수 (R²)", value=f"{r2:.3f}")
    with col2:
        st.info(
            "R²(결정계수)은 **0~1 사이의 숫자로, 1에 가까울수록 "
            "'연도만으로 평균기온을 얼마나 잘 설명하는지'가 높다는 뜻**이에요. "
            "다만 기온에는 연도 외에도 다양한 변수가 있으니 참고용으로 봐주세요."
        )

    with st.expander(f"ℹ️ 학습에 사용한 연도: {train_year_min}년 ~ {train_year_max}년 (총 {len(train_df)}개 해)"):
        st.write(
            f"- 관측일수가 **{MIN_DAYS_FOR_FULL_YEAR}일 미만**인 해와 "
            f"**올해({this_year}년, 아직 진행 중이라 평균이 왜곡될 수 있어요)**는 학습에서 제외했어요."
        )
        if len(excluded) > 0:
            st.dataframe(
                excluded[["연도", "관측일수", "연평균기온"]]
                .rename(columns={"연평균기온": "연평균기온(참고용)"})
                .reset_index(drop=True),
                use_container_width=True,
            )

    st.divider()

    # --- 슬라이더로 연도 선택 ---
    st.markdown("### 🔮 연도를 골라 예상 기온을 확인해보세요")
    selected_year = st.slider(
        "연도 선택",
        min_value=1900,
        max_value=2100,
        value=this_year,
        step=1,
    )

    predicted_temp = predict_temperature(model, selected_year)

    # 학습 데이터 범위를 벗어난 연도라면 주의 문구를 보여줘요.
    is_out_of_range = selected_year < train_year_min or selected_year > train_year_max

    st.markdown(
        f"""
        <div style="text-align:center; padding: 20px; border-radius: 16px;
                    background-color: #FFF4E6; margin-bottom: 10px;">
            <div style="font-size: 18px; color:#555;">{selected_year}년 서울 예상 평균기온</div>
            <div style="font-size: 56px; font-weight: 700; color:#E8590C;">
                {predicted_temp:.1f} °C
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_out_of_range:
        st.warning(
            f"⚠️ **참고용, 조심해주세요!** 이 예측은 학습에 사용한 데이터 범위"
            f"({train_year_min}년 ~ {train_year_max}년)를 벗어난 연도예요. "
            "먼 과거나 먼 미래는 직선을 단순히 연장한 값일 뿐, 실제와 크게 다를 수 있어요."
        )

    st.divider()

    # --- Plotly 그래프: 실제 데이터 + 회귀 직선 ---
    st.markdown("### 📈 실제 연도별 평균기온과 학습한 직선")

    fig = go.Figure()

    # 학습에 사용한 점 (파란 점)
    fig.add_trace(
        go.Scatter(
            x=train_df["연도"],
            y=train_df["연평균기온"],
            mode="markers",
            name="실제 연평균기온 (학습에 사용)",
            marker=dict(color="#1971C2", size=6),
        )
    )

    # 학습에서 제외한 점 (회색 점) - 왜곡 가능성이 있어 참고만 하도록 표시
    if len(excluded) > 0:
        fig.add_trace(
            go.Scatter(
                x=excluded["연도"],
                y=excluded["연평균기온"],
                mode="markers",
                name="제외된 해 (관측 부족/진행 중)",
                marker=dict(color="#ADB5BD", size=6, symbol="x"),
            )
        )

    # 회귀 직선: 슬라이더가 다루는 1900~2100년 전체 범위로 길게 그려서
    # 미래/과거로 갈수록 점선처럼 흐릿하게 보이도록 구간을 나눠요.
    line_years = np.arange(1900, 2101)
    line_preds = model.predict(line_years.reshape(-1, 1))

    in_range_mask = (line_years >= train_year_min) & (line_years <= train_year_max)

    fig.add_trace(
        go.Scatter(
            x=line_years[in_range_mask],
            y=line_preds[in_range_mask],
            mode="lines",
            name="학습한 직선 (신뢰 구간)",
            line=dict(color="#E8590C", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=line_years[~in_range_mask],
            y=line_preds[~in_range_mask],
            mode="lines",
            name="직선 연장 (참고용, 조심!)",
            line=dict(color="#E8590C", width=2, dash="dash"),
        )
    )

    # 선택한 연도를 별표로 표시
    fig.add_trace(
        go.Scatter(
            x=[selected_year],
            y=[predicted_temp],
            mode="markers",
            name=f"{selected_year}년 예측값",
            marker=dict(color="#F03E3E", size=14, symbol="star"),
        )
    )

    fig.update_layout(
        xaxis_title="연도",
        yaxis_title="평균기온 (°C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=10),
        height=480,
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "데이터 출처: https://raw.githubusercontent.com/greatsong/modudata/main/data/seoul.csv "
        "· 이 예측은 단순 선형회귀 결과로, 실제 기후 변화나 이상기후를 정교하게 반영하지 않아요. "
        "재미와 참고용으로만 봐주세요 🙂"
    )


if __name__ == "__main__":
    main()
