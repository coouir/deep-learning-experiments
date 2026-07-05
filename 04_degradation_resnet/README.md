# Degradation 문제: 깊을수록 왜 학습이 더 안 될까 (CIFAR-10)

Vanishing gradient는 **BatchNorm + ReLU**로 해결했는데도, **plain(단순 적층) 네트워크는
깊어질수록 training error가 오히려 커지는** 이상한 현상이 있습니다. 과적합도, gradient
소실도 아닌 **최적화(optimization) 자체의 어려움**이죠. 이 실험은 그 현상(He et al. 2015,
*Deep Residual Learning*)을 재현하고 **residual(skip) 연결이 그것을 해결**하는 것을 보인
뒤, **residual이 왜 더 잘 학습되는지를 loss landscape로 시각화**(Li et al., 2018)
하는 데까지 나아갑니다.

## 목차

1. [실험](#1-실험)
   - [1.1 실험 개요](#11-실험-개요)
   - [1.2 가설](#12-가설)
   - [1.3 실험 설계](#13-실험-설계)
   - [1.4 실험 결과](#14-실험-결과)
     - [1.4.1 해석](#141-해석)
   - [1.5 왜 residual이 더 잘 학습되나 (Loss Landscape)](#15-왜-residual이-더-잘-학습되나-loss-landscape)
2. [실행 / 재현](#2-실행--재현)
   - [2.1 설치](#21-설치)
   - [2.2 실행](#22-실행)
   - [2.3 결과물](#23-결과물)
   - [2.4 디렉터리 구조](#24-디렉터리-구조)

## 1. 실험

### 1.1 실험 개요

- **데이터**: CIFAR-10 (표준 증강: 4px pad random crop + horizontal flip)
- **모델**: He et al. CIFAR 구조 (`6n+2` 층). 두 계열을 비교:
  - **plain**: conv-BN-ReLU 블록을 그냥 쌓음
  - **residual**: 완전히 동일하되 블록마다 **skip 연결** 추가 (`out = relu(F(x) + x)`)
- **깊이**: 기본 `20`, `56`층 — 두 계열 각각 학습해 총 4개 모델
- 두 계열 모두 **BN+ReLU 동일** → 차이는 오직 skip 연결 하나

> 핵심은 **training error**입니다. 깊은 모델이 train error가 더 높다면, 이는 과적합
> (그건 test가 나빠짐)도 gradient 소실(BN이 처리)도 아닌 **최적화 실패**라는 뜻입니다.

### 1.2 가설

- **plain**: 20 → 56층으로 깊어지면 **training error가 오히려 커진다**(degradation).
  깊은 항등 사상(identity mapping)조차 최적화로 찾기 어렵기 때문.
- **residual**: skip 연결이 있으면 깊어져도 **training error가 나빠지지 않는다**.
  블록이 잔차(residual)만 학습하면 되어 항등 사상이 기본값이 되기 때문.

### 1.3 실험 설계

- 데이터·옵티마이저·epoch을 고정하고 **깊이와 skip 유무만** 바꾼다.
- 최적화: SGD(momentum 0.9, nesterov), weight decay 5e-4, LR 0.1 → cosine 감소.
- 매 epoch **training error(%)** 와 **test error(%)** 를 기록.
- He 초기화 + BN → 두 계열 모두 gradient 소실 없이 학습 가능한 상태에서 비교.

**측정 지표**

| 지표 | 의미 |
|------|------|
| `train_err` | 학습 정확도의 오류율 — **degradation의 핵심 지표** |
| `test_err` | 일반화 성능 (과적합이 아님을 함께 확인) |

### 1.4 실험 결과

로컬 **Apple Silicon MPS**, 20 epoch, `--seed 42` 기준입니다.

| 모델 | 깊이 | 파라미터 수 | train err | test err |
|------|-----:|------------:|----------:|---------:|
| plain-20   | 20 | 269,722 | 9.28% | 11.56% |
| **plain-56**   | 56 | 853,018 | **35.47%** | 33.58% |
| resnet-20  | 20 | 272,474 | 6.83% | 9.97% |
| **resnet-56**  | 56 | 855,770 | **4.66%** | 9.02% |

**깊이 20 → 56에서 train error 변화**

| 계열 | train err (20층 → 56층) | 판정 |
|------|------------------------|------|
| plain  | 9.28% → **35.47%** (**+26.2%p**) | 🔴 DEGRADES (깊을수록 나빠짐) |
| residual | 6.83% → **4.66%** (−2.2%p) | 🟢 OK (깊을수록 오히려 개선) |

![training error 곡선](assets/error_curves.png)
![깊이별 최종 error](assets/error_vs_depth.png)

#### 1.4.1 해석

**degradation이 뚜렷하게 재현됐고, residual이 그것을 해결했다.**

1. **plain은 깊어질수록 train error가 급증한다.** 20층 9.28% → 56층 **35.47%**
   (+26.2%p). BN+ReLU로 gradient는 정상인데도 깊은 plain 네트워크가 **학습 데이터조차
   제대로 맞추지 못한다** — 전형적인 degradation.
2. **residual은 반대로 깊을수록 좋아진다.** resnet-20 6.83% → resnet-56 **4.66%**.
   skip 연결로 각 블록이 잔차만 학습하면 되니, 깊이가 최적화의 걸림돌이 되지 않는다.
3. **과적합이 아니다.** plain-56은 test error도 33.58%로 함께 나쁘다. 과적합이라면
   train은 낮고 test만 높아야 하는데, **train error 자체가 높다** → 원인은 일반화가
   아니라 **최적화(optimization)**.
4. 손실 곡선에서도 `plain-56`(주황 실선)만 홀로 높이 갇혀 있고, 나머지 셋은 낮게
   수렴한다. 특히 `resnet-56`이 가장 낮다.

##### 층별 gradient 크기 — 정말 vanishing이 아닌가?

"BN+ReLU로 vanishing gradient는 해결됐다"는 전제를 직접 확인하려고, 초기화 시점에
고정 배치로 **각 conv 층의 gradient L2 norm**을 측정했다.

![층별 gradient 크기](assets/grad_norms.png)

| 모델 | conv 수 | 최소 | 최대 | 평균 |
|------|--------:|-----:|-----:|-----:|
| plain-20  | 19 | 0.074 | 0.40 | 0.15 |
| resnet-20 | 19 | 0.110 | 0.33 | 0.18 |
| **plain-56**  | 55 | 0.110 | **181.9** | **12.75** |
| resnet-56 | 55 | 0.139 | 2.10 | 0.38 |

1. **어떤 층도 gradient가 0으로 사라지지 않는다** (최소값이 모두 0.07 이상). 즉
   BN+ReLU 덕에 **vanishing gradient는 실제로 일어나지 않았다** — degradation의 원인이
   아니다.
2. **대신 깊은 plain 망은 gradient가 층마다 극단적으로 불균형**하다. `plain-56`은
   입력측 층에서 ~180까지 치솟았다가 출력측으로 갈수록 ~0.1로, **1000배 넘게** 요동친다
   (exploding/ill-conditioned). 이렇게 스케일이 엉망이면 SGD로 안정적으로 내려가기 어렵다.
3. **residual은 gradient를 균일하게 유지**한다. `resnet-56`은 55개 층 내내 대략 0.1~2
   범위에 머문다 — skip 연결이 gradient 흐름을 잘 조건화(well-conditioned)해, 깊이가
   최적화의 걸림돌이 되지 않는다.

### 1.5 왜 residual이 더 잘 학습되나 (Loss Landscape)

degradation이 "일어난다"는 건 봤다. 그럼 residual은 **왜** 더 잘 최적화될까? 답은 loss
surface의 모양에 있다 (Li et al., 2018, *Visualizing the Loss Landscape of Neural Nets*).
학습된 가중치 `θ*` 주변을 **filter-normalized 2D 평면**(`θ* + α·d1 + β·d2`)에서 그린다 —
필터별로 방향을 가중치 norm에 맞춰 정규화해야 서로 다른 망의 surface를 공정하게 비교할 수 있다.

| 모델 | 중심 loss (θ*) | subset train err | surface 형태 |
|------|---------------:|-----------------:|--------------|
| plain-56  | 0.91 | 30.25% | 비볼록·여러 봉우리, 좁고 굽은 골 |
| resnet-56 | **0.07** | **2.20%** | 매끄러운 넓은 그릇 (near-convex) |

![loss landscape (plain vs resnet)](assets/loss_landscape.png)

- **plain-56**: 학습된 최소(★)를 조금만 벗어나도 여러 방향에서 loss가 봉우리(~13)로
  치솟고, 최소가 좁고 굽은 골에 갇힌다. **이 험한 지형이 곧 degradation의 정체다.**
- **resnet-56**: 중심을 둘러싼 완만한 near-convex 그릇이라 어디서 출발해도 최소로 잘
  내려가고, 더 깊고 좋은 최소(중심 loss 0.07, train err 2.2%)를 찾는다.

> #### 핵심 결론
> Vanishing gradient를 BN+ReLU로 없애도 **깊은 plain 망은 최적화가 어려워 train error가
> 커진다(degradation).** 그 원인은 gradient 소실이 아니라(gradient는 살아있음) **험하고
> 비볼록한 loss 지형**이다. **skip 연결 하나**가 그 지형을 매끄러운 그릇으로 바꿔 최적화를
> 쉽게 만든다 — 이것이 ResNet이 더 깊고 더 잘 학습되는 이유다.

## 2. 실행 / 재현

### 2.1 설치

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> 코드가 CUDA → Apple Silicon(MPS) → CPU 순으로 디바이스를 자동 선택합니다.
> CIFAR-10 + 깊은 CNN이라 **GPU 권장**입니다. (위 결과는 로컬 MPS로 얻었습니다.)

> **CIFAR 다운로드 주의.** `src/data.py`는 표준적으로 torchvision으로 CIFAR-10을
> 받지만(`cs.toronto.edu`), 이 서버가 종종 심하게 느립니다. 그럴 땐 빠른 미러에서 받아
> `data/cifar10_tensors.pt`(정규화된 텐서 캐시)를 만들어 두면 `load_cifar`가 그 캐시를
> 먼저 사용합니다. (캐시는 gitignore 대상)

### 2.2 실행

**① degradation 실험** (`main.py`):

```bash
python main.py                                  # 깊이 20 & 56, plain + residual
python main.py --depths 20 32 44 56 --epochs 30 # 더 촘촘한 깊이 스윕
python main.py --depths 20 56 --device mps      # Apple Silicon GPU
```

**② loss landscape** (`landscape.py`): plain-56 vs resnet-56를 학습해 등고선을 그림.

```bash
python landscape.py --device mps                # 21×21 격자
python landscape.py --grid 15 --loss-subset 1500  # 더 빠르게
```

`main.py`의 주요 옵션:

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--depths` | `20 56` | 비교할 깊이 목록 (각 `6n+2`) |
| `--epochs` | `20` | 모델당 학습 epoch 수 |
| `--lr` | `0.1` | 초기 학습률 (SGD, cosine 감소) |
| `--weight-decay` | `5e-4` | 가중치 감쇠 |
| `--batch-size` | `128` | 배치 크기 |
| `--device` | `auto` | `auto`/`cpu`/`mps`/`cuda` |

### 2.3 결과물

- `results.csv` — 모델별 최종 train/test error
- `history.json` — epoch별 error 전체 기록
- `error_curves.png` — training error vs epoch (plain 실선 / residual 점선)
- `error_vs_depth.png` — 깊이별 최종 train/test error (계열별 선)
- `grad_norms.png` / `grad_norms.csv` — 초기화 시 층별 gradient L2 norm
- `loss_landscape.png` / `landscape_grids.npz` — plain vs residual loss 등고선 (`landscape.py`)

### 2.4 디렉터리 구조

```
04_degradation_resnet/
├── main.py                # ① degradation 스윕 + gradient 분석 (진입점)
├── landscape.py           # ② loss landscape 시각화 (진입점)
├── requirements.txt
├── src/
│   ├── data.py            # CIFAR-10 로딩(텐서 캐시) + GPU-side 증강
│   ├── models.py          # plain/residual CIFAR 네트워크 (6n+2)
│   ├── engine.py          # 학습/평가, train_model, 시드·디바이스
│   ├── report.py          # degradation 표/CSV/JSON/그래프 저장
│   ├── gradients.py       # 초기화 시 층별 gradient norm 분석
│   └── landscape.py       # filter-normalized 방향 + 격자 loss + 등고선
├── assets/                # README용 그래프 (git 추적)
├── data/                  # CIFAR-10 (gitignore)
└── results/               # 실행 결과물 (gitignore)
```
