# 오토인코더로 보는 Dropout의 과적합 억제 효과

Dropout이 **정규화(regularization)** 로서 과적합을 줄이는지, 오토인코더로 직접
확인하는 실험입니다. 일부러 과적합되기 쉬운 조건(작은 학습셋)을 만든 뒤, Dropout
비율을 바꿔가며 **train과 test 재구성 오차(MSE)의 격차**가 줄어드는지 봅니다.

## 목차

1. [실험](#1-실험)
   - [1.1 실험 개요](#11-실험-개요)
   - [1.2 가설](#12-가설)
   - [1.3 실험 설계](#13-실험-설계)
   - [1.4 실험 결과](#14-실험-결과)
     - [1.4.1 해석](#141-해석)
2. [실행 / 재현](#2-실행--재현)
   - [2.1 설치](#21-설치)
   - [2.2 실행](#22-실행)
   - [2.3 결과물](#23-결과물)
   - [2.4 디렉터리 구조](#24-디렉터리-구조)

## 1. 실험

### 1.1 실험 개요

- **모델**: 대칭 MLP 오토인코더 (784 → 512 → 256 → 64 → 256 → 512 → 784)
- **데이터**: MNIST **500장만** 학습, 평가는 **전체 테스트셋(10,000장)**
- **비교**: 동일 구조에서 Dropout 비율만 바꿔 학습 — 기본 `0.0`, `0.05`, `0.1`, `0.2`, `0.3`
- Dropout은 인코더·디코더의 각 은닉층 ReLU 뒤에 배치 (잠재 코드·최종 복원층 제외)

> **왜 학습셋을 500장으로 줄이나?** 용량이 큰 오토인코더에 데이터가 적으면 학습
> 이미지를 통째로 "외워버려" train 오차는 낮지만 test 오차는 높아집니다. 즉 과적합이
> 뚜렷하게 드러나는 조건이라, Dropout의 효과를 관찰하기 좋습니다.

### 1.2 가설

- **Dropout 없음(0.0)**: 학습 이미지를 외워 **train/test 격차가 크다**(과적합).
- **Dropout 있음(>0)**: 매 스텝 뉴런을 무작위로 끄므로 특정 뉴런에 대한 공동적응을
  막아 **격차가 줄고 test 오차도 낮아진다**(일반화 개선).
- 단, **Dropout이 너무 크면**(예: 0.5 이상) 표현력이 부족해져 train·test 모두
  나빠지는(과소적합) 지점이 나타날 수 있다.

### 1.3 실험 설계

- 모델·데이터·시드·epoch을 고정하고 **Dropout 비율만** 바꾼다.
- 재구성 손실은 **MSE** (출력 Sigmoid, 픽셀 `[0,1]`).
- **측정은 항상 eval 모드(Dropout OFF)** 에서 한다. Dropout은 학습 전용 기법이므로,
  꺼진 상태로 재보아야 "얼마나 잘 일반화하는가"를 공정하게 비교할 수 있다.

**측정 지표**

| 지표 | 의미 |
|------|------|
| `train_mse` | 학습셋(500장) 재구성 오차 |
| `test_mse` | 테스트셋 재구성 오차 — 일반화 성능 |
| `gap` = test − train | **과적합 정도** (핵심 지표) |

### 1.4 실험 결과

**Google Colab T4 GPU (CUDA)**, 학습 500장, 300 epoch, `--seed 42` 기준입니다.

| Dropout | 파라미터 수 | train MSE | test MSE | gap (test−train) |
|--------:|------------:|----------:|---------:|-----------------:|
| 0.0    | 1,100,112 | 0.00643 | 0.03460 | 0.02818 |
| 0.05   | 1,100,112 | 0.00391 | 0.03078 | 0.02687 |
| **0.1** | 1,100,112 | 0.00395 | **0.03001** | 0.02606 |
| 0.2    | 1,100,112 | 0.00563 | 0.03047 | 0.02484 |
| 0.3    | 1,100,112 | 0.00759 | 0.03013 | 0.02254 |

![train/test 손실 곡선](assets/loss_curves.png)
![test MSE와 과적합 격차](assets/gap_bars.png)
![Dropout별 테스트 재구성](assets/reconstructions.png)

#### 1.4.1 해석

**Dropout의 과적합 억제 효과가 뚜렷하게 나타났다.**

1. **Baseline(0.0)은 강하게 과적합한다.** train 0.0064 ≪ test 0.0346. 손실 곡선에서
   train(실선)은 계속 내려가지만 test(점선)는 평평해지고, dropout=0의 test가 가장 높다.
2. **Dropout이 test 오차를 낮춘다(일반화 개선).** test MSE가 `dropout=0.1`에서 최저
   (0.0300, baseline 대비 **−13%**). 격차만 주는 게 아니라 처음 보는 데이터의 복원
   자체가 좋아졌다 — sweet spot ≈ 0.1.
3. **과적합 격차는 단조 감소한다.** 0.0282 → 0.0225 (dropout 0 → 0.3). 규제가 셀수록
   학습 이미지를 덜 외운다.
4. **재구성 이미지**: 차이는 미묘하지만, 가장 어려운 숫자에서 baseline이 더 거칠고
   적절한 Dropout이 더 안정적으로 복원한다.

##### 가중치 분석 — "Dropout = 작은 가중치"는 사실이 아니었다

![층별 평균 |가중치|](assets/weight_norms.png)
![1차 인코더 필터](assets/filters.png)

가중치를 층별로 보면 흔한 직관(Dropout ≈ weight decay → 가중치 축소)과 **어긋난다**.

- **첫 인코더층(L1)만** Dropout이 클수록 살짝 작아진다 (0.035 → 0.030).
- **깊은 층 L3~L6은 오히려 커진다** (L4 0.070 → 0.079, L6 0.030 → 0.043). 뉴런을
  무작위로 끄는 것을 보상하려면 남은 연결이 더 강해져야 하기 때문으로 보인다.

즉 이 실험에서 Dropout의 규제 효과는 **"가중치를 작게 만드는 것"이 아니라
"일반화를 좋게 하고 과적합 격차를 줄이는 것"** 으로 나타났다. 필터 시각화에서는
Dropout이 있는 쪽이 획(stroke) 구조가 조금 더 뚜렷한 경향(공동적응 감소, cf.
Srivastava et al. 2014)이 보이지만 차이는 미묘하다.

> #### 핵심 결론
> 작은 학습셋으로 과적합을 유도하자 **Dropout은 test 재구성 오차를 낮추고(최적 ≈ 0.1,
> −13%) train/test 격차를 단조롭게 줄여** 규제 효과를 분명히 보였다. 다만 그 효과가
> "가중치 축소"로 나타나리라는 직관은 빗나갔다 — 깊은 층 가중치는 오히려 커졌다.

## 2. 실행 / 재현

### 2.1 설치

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> 코드가 CUDA → Apple Silicon(MPS) → CPU 순으로 디바이스를 자동 선택합니다.
> 학습셋이 작아 실행은 금방 끝납니다.

### 2.2 실행

```bash
python main.py                                   # dropout 0/0.05/0.1/0.2/0.3, 300 epoch
python main.py --dropouts 0 0.1 0.3 --epochs 150
python main.py --train-size 1000 --device mps    # 과적합 약하게, MPS 사용
```

> 위 결과는 **Google Colab T4 GPU**에서 `colab-cli`로 실행해 얻었습니다
> (`colab new → upload → exec → download → stop`). 로컬 MPS/CPU에서도 `--device`로
> 동일 실험을 돌릴 수 있습니다.

주요 옵션:

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--dropouts` | `0.0 0.05 0.1 0.2 0.3` | 비교할 Dropout 비율 목록 |
| `--epochs` | `300` | 실험당 학습 epoch 수 |
| `--train-size` | `500` | 과적합을 유도하는 학습 subset 크기 |
| `--latent-dim` | `64` | 오토인코더 잠재 차원 |
| `--lr` | `1e-3` | 학습률 (Adam) |
| `--seed` | `42` | 랜덤 시드 |
| `--device` | `auto` | `auto`/`cpu`/`mps`/`cuda` |

### 2.3 결과물

- `results.csv` — Dropout별 최종 train/test MSE·gap 요약
- `history.json` — epoch별 손실 전체 기록
- `loss_curves.png` — train(실선)·test(점선) MSE 곡선
- `gap_bars.png` — 최종 test MSE와 과적합 격차 막대
- `reconstructions.png` — Dropout별 테스트 숫자 재구성 그리드
- `weight_norms.png` — 층별 평균 |가중치| (Dropout별)
- `filters.png` — 1차 인코더 필터 시각화 (Dropout별)

### 2.4 디렉터리 구조

```
03_dropout_autoencoder/
├── main.py                # Dropout 스윕 실행 (진입점)
├── requirements.txt
├── src/
│   ├── data.py            # MNIST 로딩 + 소규모 학습 subset
│   ├── models.py          # Dropout 비율 조절 가능한 오토인코더
│   ├── engine.py          # 학습/평가(eval 모드 측정), 시드·디바이스
│   ├── report.py          # 표/CSV/JSON/그래프·재구성 시각화 저장
│   └── weights.py         # 가중치 크기·층별 필터 분석
├── assets/                # README용 그래프 (git 추적)
├── data/                  # MNIST 자동 다운로드 (gitignore)
└── results/               # 실행 결과물 (gitignore)
```
