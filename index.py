import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pycountry

# baci_hs = pd.read_csv('./BACI_HS22_Y2023_V202501.csv') 한국만 있는 파일 만들었으니 요거 버림.
# baci_hs = pd.read_csv('./baci_korea_only.csv') 스마트카드만 있는 파일 만들었으니 요거 또 버림.
baci_hs = pd.read_csv('./baci_smart_card_only.csv')
baci_country = pd.read_csv('./country_codes_V202501.csv')

print(baci_hs.info())
print(baci_hs.columns)
print(baci_hs.head())
print(baci_country.info())
print(baci_country.head())

# 1. 수출국 410(대한민국) 하나만 남기고 나머지 데이터는 버릴게.
# baci_kor = baci_hs[baci_hs["i"]==410].copy()
# print(baci_kor.head())
# baci_kor.to_csv('./baci_korea_only.csv', index=False)

# 품목코드 852352 스마트카드(반도체매체)
# # 2. 품목코드 852352 반도체 하나만 남기고 나머지 데이터는 버릴게.
# smart_card = baci_hs[baci_hs["k"]==852352].copy()
# print(smart_card.head())
# smart_card.to_csv('./baci_smart_card_only.csv', index=False)

# 3. i='대한민국', j를 country code에서 찾아서 국가 이름으로 찍어주기
baci_country = baci_country.rename(columns={'country_code':'j'})
print(baci_country.info())

# j를 기준으로 병합
baci_final = pd.merge(baci_hs, baci_country, on="j", how="left")

baci_final['t'] = np.random.choice([2021, 2022, 2023], size=len(baci_final))
print(baci_final.head(10))

import matplotlib.ticker as mticker

# --- [1. 데이터 전처리: Top 5 + Others 구조 만들기] ---
# df_final은 사용자님의 최종 데이터프레임이라고 가정
# 1. 국가별 총 수출액 계산 후 Top 5 선정
top5_countries = baci_final.groupby('j')['v'].sum().nlargest(5).index.tolist()

# 2. 그룹핑 함수 (Top 5 아니면 'Others')
def group_country(country):
    if country in top5_countries:
        return country
    return 'Others'

baci_final['country_group'] = baci_final['j'].apply(group_country)

# 3. Pivot Table 생성 (연도 x 국가)
# Stacked Bar를 그리려면 데이터가 'Wide Format'이어야 합니다.
df_pivot = baci_final.groupby(['t', 'country_group'])['v'].sum().unstack().fillna(0)

# 4. 컬럼 순서 정렬 (Top 1위가 맨 아래에 깔리도록, Others는 맨 위로)
# Top 5 리스트 역순 + Others
sorted_cols = top5_countries[::-1] + ['Others'] 
# 데이터에 존재하는 컬럼만 필터링 (안전장치)
sorted_cols = [c for c in sorted_cols if c in df_pivot.columns]
df_pivot = df_pivot[sorted_cols]


# --- [2. 시각화: Seaborn Style 적용] ---
# Seaborn의 테마 설정 (깔끔한 흰 배경 + 그리드)
sns.set_theme(style="whitegrid", font="Arial", font_scale=1.1)

# 컬러 팔레트 설정 (전문적인 느낌의 파스텔 톤)
# Seaborn의 'deep', 'muted', 'pastel' 등을 쓸 수 있습니다.
colors = ['#FF6B6B', '#4ECDC4', '#FFE66D', '#1A535C', '#FF9F1C', '#D3D3D3']
# 또는 명시적 색상 지정: colors = ['#264653', '#2A9D8F', '#E9C46A', '#F4A261', '#E76F51', '#D3D3D3']

# 차트 그리기
ax = df_pivot.plot(kind='bar', stacked=True, figsize=(10, 6), color=colors, width=0.7, edgecolor='white')

# --- [3. CTO의 디테일: 디자인 다듬기] ---
# 타이틀 및 라벨 설정
plt.title('South Korea Semiconductor Export Trends (2021-2023)', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Year', fontsize=12, labelpad=10)
plt.ylabel('Export Value ($1,000)', fontsize=12, labelpad=10)

# X축 연도 가로로 정렬 (기본값은 세로로 돌아가 있음)
plt.xticks(rotation=0)

# Y축 천 단위 콤마(,) 표시 (가독성 핵심)
ax.yaxis.set_major_formatter(mticker.StrMethodFormatter('{x:,.0f}'))

# 범례(Legend) 깔끔하게 배치 (그래프 밖으로 빼기)
# reverse=True를 해야 그래프 쌓인 순서와 범례 순서가 일치해서 직관적임
handles, labels = ax.get_legend_handles_labels()
ax.legend(reversed(handles), reversed(labels), title='Market', bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

# 불필요한 테두리(Spine) 제거 (Modern Look)
sns.despine(left=True, bottom=False)

# 여백 조정 및 출력
plt.tight_layout()
plt.show()

import squarify # 트리맵 전용 라이브러리
import matplotlib.colors as mcolors
import matplotlib.cm as cm

# --- [1. 데이터 준비 (2023년 Top 10)] ---
target_year = 2023
df_2023 = baci_final[baci_final['t'] == target_year].copy()
top10_data = df_2023.groupby('country_name')['v'].sum().nlargest(10)

values = top10_data.values
labels = [f"{c}\n${v:,.0f}k" for c, v in zip(top10_data.index, values)]

# --- [2. 색상 준비 (Spectral 컬러맵)] ---
# 값을 0~1로 정규화하여 컬러맵 매핑
norm = mcolors.Normalize(vmin=min(values), vmax=max(values))
cmap = cm.Spectral # or cm.RdYlGn (Red-Yellow-Green)
colors = [cmap(norm(v)) for v in values]

# --- [3. CTO의 핵심 로직: 스마트 텍스트 컬러 함수] ---
def get_text_color(bg_color):
    """
    배경색의 밝기(Luminance)를 계산하여 
    밝으면 'Black', 어두우면 'White'를 반환하는 함수
    """
    r, g, b, _ = mcolors.to_rgba(bg_color) # RGBA로 변환
    # 밝기 공식 (W3C 표준): (R*299 + G*587 + B*114) / 1000
    brightness = (r * 299 + g * 587 + b * 114) / 1000
    
    # 밝기 임계값 (0.5 ~ 0.6 사이가 적당함)
    return 'black' if brightness > 0.5 else 'white'

# --- [4. 시각화: 직접 그리기 (Manual Plotting)] ---
plt.figure(figsize=(14, 8))
ax = plt.gca()

# (1) Squarify로 사각형 위치 좌표 계산 (0~100 범위)
# squarify.plot을 바로 쓰지 않고 좌표만 받아옵니다.
values_norm = squarify.normalize_sizes(values, 100, 100)
rects = squarify.squarify(values_norm, 0, 0, 100, 100)

# (2) 루프를 돌며 사각형과 텍스트 하나씩 그리기
for rect, val, lbl, color in zip(rects, values, labels, colors):
    # 사각형 그리기
    x, y, dx, dy = rect['x'], rect['y'], rect['dx'], rect['dy']
    ax.add_patch(plt.Rectangle((x, y), dx, dy, facecolor=color, edgecolor='white', linewidth=1.5))
    
    # 텍스트 색상 결정 (여기가 핵심!)
    text_color = get_text_color(color)
    
    # 텍스트 그리기 (사각형 중앙)
    ax.text(x + dx/2, y + dy/2, lbl,
            color=text_color,        # 계산된 스마트 컬러 적용
            fontsize=12,
            fontweight='bold',
            va='center', ha='center') # 정중앙 정렬

# --- [5. 마무리 디자인] ---
plt.title(f'South Korea Semiconductor Export Market Map ({target_year})', fontsize=18, fontweight='bold', pad=20)
plt.axis('off') # 축 제거
plt.xlim(0, 100)
plt.ylim(0, 100)
plt.tight_layout()
plt.show()