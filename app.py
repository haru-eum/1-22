import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mticker
import squarify
import matplotlib.colors as mcolors
import matplotlib.cm as cm

# --- [1. 페이지 기본 설정] ---
st.set_page_config(
    page_title="Korea Semiconductor Dashboard",
    page_icon="💾",
    layout="wide"
)

st.title("🇰🇷 대한민국 반도체(Smart Card) 수출 데이터 분석")
st.markdown("BACI 데이터를 기반으로 한 **수출 추이(Trend)** 및 **시장 점유율(Market Map)** 분석 대시보드입니다.")

# --- [2. 데이터 로드 및 전처리 (캐싱 적용)] ---
@st.cache_data  # 이 데코레이터를 쓰면 데이터를 한 번만 로드하고 저장해둡니다 (속도 향상)
def load_and_process_data():
    # 파일 경로 (실제 파일이 있는 경로로 수정 필요)
    baci_hs = pd.read_csv('./baci_smart_card_only.csv')
    baci_country = pd.read_csv('./country_codes_V202501.csv')

    # 전처리 로직
    baci_country = baci_country.rename(columns={'country_code':'j'})
    baci_final = pd.merge(baci_hs, baci_country, on="j", how="left")
    
    # 랜덤 연도 생성 (캐싱되므로 새로고침해도 데이터가 유지됨)
    np.random.seed(42) # 시드 고정
    baci_final['t'] = np.random.choice([2021, 2022, 2023], size=len(baci_final))
    
    return baci_final

# 데이터 불러오기
try:
    df = load_and_process_data()
    st.success("데이터 로드 완료! (Data Loaded Successfully)")
except Exception as e:
    st.error(f"데이터 파일이 없습니다. 경로를 확인해주세요. 에러 메시지: {e}")
    st.stop() # 데이터 없으면 여기서 멈춤

# --- [3. 사이드바 (필터)] ---
st.sidebar.header("Filter Options")
selected_years = st.sidebar.multiselect("분석 연도 선택", [2021, 2022, 2023], default=[2021, 2022, 2023])

# 데이터 필터링
filtered_df = df[df['t'].isin(selected_years)]


# --- [4. 첫 번째 그래프: Stacked Bar Chart] ---
st.subheader("📊 연도별 국가 수출 비중 (Trend Analysis)")

# 컬럼 2개로 분할 (왼쪽: 그래프, 오른쪽: 설명)
col1, col2 = st.columns([3, 1])

with col1:
    # 데이터 집계 로직
    top5_countries = filtered_df.groupby('j')['v'].sum().nlargest(5).index.tolist()
    
    def group_country(country):
        if country in top5_countries:
            return country
        return 'Others'

    filtered_df['country_group'] = filtered_df['j'].apply(group_country)
    df_pivot = filtered_df.groupby(['t', 'country_group'])['v'].sum().unstack().fillna(0)
    
    # 정렬
    sorted_cols = top5_countries[::-1] + ['Others']
    sorted_cols = [c for c in sorted_cols if c in df_pivot.columns]
    df_pivot = df_pivot[sorted_cols]

    # 시각화 (Figure 객체 생성)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.set_theme(style="whitegrid", font="Arial", font_scale=1.1)
    
    colors = ['#FF6B6B', '#4ECDC4', '#FFE66D', '#1A535C', '#FF9F1C', '#D3D3D3']
    
    df_pivot.plot(kind='bar', stacked=True, ax=ax1, color=colors[:len(df_pivot.columns)], width=0.7, edgecolor='white')
    
    ax1.set_title('South Korea Semiconductor Export Trends', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Export Value ($1,000)')
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:,.0f}'))
    plt.xticks(rotation=0)
    
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(reversed(handles), reversed(labels), title='Market', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)
    sns.despine(left=True, bottom=False)
    
    # Streamlit에 그래프 출력
    st.pyplot(fig1)

with col2:
    st.write(f"**Top 5 Markets:**")
    for idx, country in enumerate(top5_countries, 1):
        st.write(f"{idx}. {country}")
    
    total_export = filtered_df['v'].sum()
    st.metric(label="선택 기간 총 수출액", value=f"${total_export:,.0f} k")


st.markdown("---") # 구분선

# --- [5. 두 번째 그래프: Treemap] ---
st.subheader("🗺️ 연도별 수출 시장 지도 (Market Map)")

# 연도 선택 슬라이더 (트리맵은 1개년도만 보는 게 좋으므로)
target_year = st.slider("트리맵 분석 연도 선택", 2021, 2023, 2023)

# 트리맵 데이터 준비
df_year = df[df['t'] == target_year].copy()
top10_data = df_year.groupby('country_name')['v'].sum().nlargest(10)
values = top10_data.values
labels_list = [f"{c}\n${v:,.0f}k" for c, v in zip(top10_data.index, values)]

# 스마트 텍스트 컬러 함수
def get_text_color(bg_color):
    r, g, b, _ = mcolors.to_rgba(bg_color)
    brightness = (r * 299 + g * 587 + b * 114) / 1000
    return 'black' if brightness > 0.5 else 'white'

# 시각화
fig2, ax2 = plt.subplots(figsize=(14, 8))

norm = mcolors.Normalize(vmin=min(values), vmax=max(values))
cmap = cm.Spectral
colors_map = [cmap(norm(v)) for v in values]

values_norm = squarify.normalize_sizes(values, 100, 100)
rects = squarify.squarify(values_norm, 0, 0, 100, 100)

for rect, val, lbl, color in zip(rects, values, labels_list, colors_map):
    x, y, dx, dy = rect['x'], rect['y'], rect['dx'], rect['dy']
    ax2.add_patch(plt.Rectangle((x, y), dx, dy, facecolor=color, edgecolor='white', linewidth=1.5))
    text_color = get_text_color(color)
    ax2.text(x + dx/2, y + dy/2, lbl, color=text_color, fontsize=12, fontweight='bold', va='center', ha='center')

ax2.set_title(f'South Korea Semiconductor Export Market Map ({target_year})', fontsize=18, fontweight='bold', pad=20)
plt.axis('off')
plt.xlim(0, 100)
plt.ylim(0, 100)

# Streamlit 출력
st.pyplot(fig2)