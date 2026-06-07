# 머신러닝 특성 공학 파이프라인 과제 - Titanic

> 컴퓨터공학과 4학년 / 머신러닝 과제
> 실제 데이터(Titanic)에 대한 ML Pipeline 구현 및 전처리 전략 비교 분석

## 📁 파일 구성

| 파일 | 설명 |
|---|---|
| `ML_FeatureEngineering_Titanic.ipynb` | **메인 제출물** (실행 결과 포함) |
| `requirements.txt` | Python 패키지 의존성 |
| `README.md` | 본 문서 |

## 🚀 실행 방법

```bash
# 1. 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

# 2. 의존성 설치
pip install -r requirements.txt

# 3. Jupyter 실행
jupyter notebook ML_FeatureEngineering_Titanic.ipynb
```

데이터셋은 `seaborn`의 내장 Titanic을 사용하므로 **별도 다운로드가 필요 없다.**
(원본 Kaggle Titanic과 동일한 891행 구조)

## 🧭 노트북 구성

| Section | 내용 |
|---|---|
| **STEP 1** | 데이터 준비 · 컬럼 설명 · 데이터 누설 컬럼 제거 |
| **STEP 2** | EDA — 결측치, 이상치(IQR), Histogram, Boxplot, Heatmap, Countplot |
| **STEP 3** | Feature Engineering — Imputation/Encoding/Scaling 비교 + 파생변수 4종 |
| **STEP 4** | Feature Selection — RF Importance · SelectKBest · RFE |
| **STEP 5** | 모델 학습 — LogReg / RF / XGBoost / LightGBM + ROC 곡선 |
| **필수 실험표** | Base / Exp-1 / Exp-2 / Exp-3 (과제 명세 그대로) |
| **가산점 7** | Pipeline 객체 + GridSearchCV (5-fold CV, ROC-AUC) |
| **가산점 8** | SHAP (Tree Explainer) — 변수 기여도 분석 |
| **가산점 9** | RF intrinsic · Permutation · SHAP 3종 중요도 통합 시각화 |
| **결론** | 과제 명세의 5개 핵심 질문에 모두 답변 |

## ✅ 과제 명세 ↔ 노트북 대응표

| 요구 항목 | 위치 |
|---|---|
| 지도학습 / 수치형+범주형 / 500+ 샘플 | STEP 1 |
| EDA 5가지 + 시각화 4종 + 분석결과 작성 | STEP 2 |
| 결측치 처리 ≥2 비교 (Mean/Median/MostFreq/Drop-NA) | STEP 3-1 |
| 인코딩 ≥2 비교 (OneHot/Label) | STEP 3-2 |
| 스케일링 ≥2 비교 (Standard/MinMax/Robust/None) | STEP 3-3 |
| 파생변수 ≥2 생성 (4개: family_size, is_alone, fare_per_person, age_group) | STEP 3-4 |
| Feature Selection 1+ 방법 + 전후 비교 | STEP 4 |
| 모델 ≥2 + 5종 평가지표(Acc/Pre/Rec/F1/AUC) | STEP 5 |
| Base / Exp-1 / Exp-2 / Exp-3 비교표 | Section 6 |
| 결론 5문항 답변 | Section 10 |

## 📊 주요 결과 요약

- **최고 모델**: LightGBM / XGBoost (Test ROC-AUC ≈ 0.85+)
- **베스트 전처리**: Median Imputation + One-Hot + Robust Scaler
- **핵심 변수 (SHAP 기준)**: `sex`, `pclass`, `fare`, `age`, `family_size`
- **파생변수 효과**: 단순 원본 변수 대비 F1 +0.03~0.05, ROC-AUC +0.02 개선

## 📦 환경

- Python 3.10+
- 작성 환경: Ubuntu / Linux (Windows·macOS에서도 동작)
- 라이브러리 버전: `requirements.txt` 참조
