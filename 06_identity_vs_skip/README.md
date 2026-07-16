# Identity 초기화 vs Skip Connection: 항등사상에서 출발만 하면 될까 (CIFAR-10)

ResNet 블록 `y = x + F(x)`는 `F`를 0으로 초기화하면 시작 시점에 **정확히 항등사상**입니다.
그런데 평범한 블록 `y = G(x)`도 모든 conv를 Dirac(항등) 필터로 초기화하면 항등사상으로
만들 수 있습니다. 두 망은 **같은 함수에서 출발**합니다. 다르게 만드는 건 오직 하나 —
resnet은 덧셈 경로가 항등사상을 **구조적으로 붙잡고** 있지만, identity 초기화는 그저 좋은
출발점일 뿐 잡아주는 것이 없습니다.

> **한 문장 질문**: 깊은 망을 항등사상에서 **출발**시키기만 하면 skip connection 없이도
> 학습되는가? 아니면 skip이 매 스텝 항등사상을 붙잡아 주는 그 구조가 본질인가?

## 목차

1. [실험](#1-실험)
   - [1.1 실험 개요](#11-실험-개요)
   - [1.2 가설](#12-가설)
   - [1.3 실험 설계](#13-실험-설계)
     - [1.3.1 세 arm을 공통 인터페이스로](#131-세-arm을-공통-인터페이스로)
     - [1.3.2 ReLU는 왜 identity 초기화를 깨지 않나](#132-relu는-왜-identity-초기화를-깨지-않나)
     - [1.3.3 채널이 바뀌는 지점의 Dirac 문제](#133-채널이-바뀌는-지점의-dirac-문제)
     - [1.3.4 drift 측정 방법](#134-drift-측정-방법)
   - [1.4 실험 결과](#14-실험-결과)
     - [1.4.1 깊이에 따른 정확도](#141-깊이에-따른-정확도)
     - [1.4.2 identity drift 궤적](#142-identity-drift-궤적)
     - [1.4.3 항등사상은 어디서 먼저 깨지나](#143-항등사상은-어디서-먼저-깨지나)
     - [1.4.4 해석](#144-해석)
2. [실행 / 재현](#2-실행--재현)
   - [2.1 설치](#21-설치)
   - [2.2 실행](#22-실행)
   - [2.3 결과물](#23-결과물)
   - [2.4 디렉터리 구조](#24-디렉터리-구조)

## 1. 실험

### 1.1 실험 개요

같은 backbone(pre-activation CIFAR ResNet, 깊이 `6n+2`)에서 **블록만 교체**해 세 arm을
비교합니다.

| arm | 블록 | 초기화 | 시작 함수 |
|------|------|--------|-----------|
| **plain** | `y = G(x)` | Kaiming | 항등사상 아님 |
| **identity** | `y = G(x)` | **Dirac(항등)** | **정확한 항등사상** |
| **resnet** | `y = x + F(x)` | Kaiming (+ `F` 0-init) | **정확한 항등사상** |

- **plain과 identity는 완전히 동일한 구조**입니다. 같은 블록 클래스(`PlainBlock`)를 쓰고,
  파라미터 수도 완전히 같으며(깊이 20에서 268,346개로 동일), stem·분류기는 비트 단위로
  같은 값입니다. **오직 블록 conv의 초기화만** 다릅니다.
- **identity와 resnet은 서로 다른 구조**지만 **둘 다 항등사상에서 출발**합니다. 그래서
  "누가 그 자리에 머무는가"를 한 축에서 직접 비교할 수 있습니다.
- 깊이 **20 / 56 / 110**을 스윕합니다. 얕을 땐 셋 다 되고, 깊어질수록 차이가 벌어져야
  하므로 깊이 스윕이 핵심입니다.
- **BatchNorm 유무**(`none` / `bn`) 두 갈래로 각각 돌립니다.

### 1.2 가설

1. **plain**은 깊으면 학습이 안 된다 (degradation).
2. **identity**는 초반엔 resnet을 따라가다, 깊이가 깊고 학습이 길어질수록 항등사상에서
   **drift 하며 뒤처진다**. plain과 resnet의 중간.
3. **resnet**이 가장 안정적이다. 깊어져도 무너지지 않는다.

핵심은 **drift가 뒤처짐의 원인**임을 보이는 것입니다 — identity와 resnet은 같은 함수에서
출발하므로, 둘의 갈라짐은 초기화가 아니라 "항등사상을 얼마나 지키느냐"에서만 나옵니다.

### 1.3 실험 설계

#### 1.3.1 세 arm을 공통 인터페이스로

세 arm은 코드에서 `(블록 종류, 초기화)` 쌍 하나로 정의됩니다
([`src/engine.py`](src/engine.py)):

```python
ARMS = {
    "plain":    ("plain",    "kaiming"),   # PlainBlock    + Kaiming
    "identity": ("plain",    "dirac"),     # PlainBlock    + Dirac   ← 구조는 plain과 동일
    "resnet":   ("residual", "kaiming"),   # ResidualBlock + Kaiming (+ F 0-init)
}
```

`plain`과 `identity`가 **같은 `"plain"` 블록**을 가리키고 초기화 문자열만 다르다는 점이
코드에 그대로 드러납니다. 학습 시작 전 [`assert_same_architecture`](src/models.py)로 두
arm의 state_dict 형상이 완전히 같은지 실제로 검사하고, `norm=none`에서는 identity·resnet이
init 시점에 **정확한 항등사상**(shape 보존 블록의 `‖block(x) − x‖/‖x‖ < 1e-5`)임을
[`check_identity_init`](src/engine.py)으로 확인한 뒤에야 학습에 들어갑니다.

#### 1.3.2 ReLU는 왜 identity 초기화를 깨지 않나

얼핏 ReLU가 항등사상을 깰 것 같습니다(`ReLU(x) ≠ x`). 하지만 **ReLU는 멱등**이라, 신호가
이미 음이 아니면 통과시킵니다. 이 실험은 **pre-activation** 순서(`BN→ReLU→conv→BN→ReLU→conv`)를
쓰고 stem이 ReLU로 끝나므로, 블록에 들어오는 신호는 항상 음이 아닙니다. 그 위에서 Dirac conv는
신호를 그대로 통과시키고 뒤따르는 ReLU는 no-op이 됩니다. 즉 **Dirac conv를 아무리 쌓아도
정확한 항등사상**이며, CReLU나 채널 미러링 같은 트릭이 필요 없습니다. (실측: 깊이 110에서도
init 시점 `fn_drift ≈ 2e-9`, float32 오차 수준.)

pre-activation을 택한 또 다른 이유는 resnet 블록이 `x + F(x)`를 **정확히** 계산하기
때문입니다(`ReLU(F(x)+x)`가 아니라). 덕분에 `‖block(h) − h‖/‖h‖`라는 **하나의 지표**가
identity에겐 "항등사상에서의 이탈", resnet에겐 "잔차 가지 크기 `‖F(h)‖/‖h‖`"를 뜻하게 되어
두 arm을 같은 축에서 비교할 수 있습니다.

> BatchNorm은 얘기가 다릅니다. `BN(x) ≠ x`(배치 통계)라 항등사상을 깹니다. 그래서 항등사상
> 자체를 깨끗이 관찰하는 헤드라인 실험은 `norm=none`이고, `bn`은 대조군입니다.

#### 1.3.3 채널이 바뀌는 지점의 Dirac 문제

`nn.init.dirac_`는 `W[i,i,중심,중심]=1`을 `i < min(in,out)`에서 채우고 나머지는 0으로
둡니다. 그래서 stage 전환(16→32, 32→64, 둘 다 stride 2)에서는:

- 늘어난 출력 채널이 0에서 시작 — 신호를 파괴하는 게 아니라 "항등 + 0 임베딩".
- `stride=2`는 conv를 `x[:, :, ::2, ::2]` 데시메이션으로 만들어 항등사상이 아님.

이건 identity arm만의 결함이 **아닙니다**. ResNet도 그 지점에선 `x`를 그대로 더할 수 없어
**projection shortcut**이 필요합니다. 세 arm 모두 같은 두 지점에서 대칭적으로 항등사상을
포기합니다. 해당 conv는 `is_transition`으로 태깅해 drift 집계에서 제외합니다. (전환 블록의
두 번째 conv는 `C→C`·stride 1이라 Dirac이 잘 정의되므로 conv 단위로 판정합니다.)

#### 1.3.4 drift 측정 방법

매 epoch(0 = init 포함) 레이어별로 세 가지를 CSV로 기록합니다([`src/drift.py`](src/drift.py)):

- **`w_drift`** = `‖W − δ‖_F / ‖δ‖_F` — 요청하신 `‖W − I‖`를 conv 폭으로 정규화. Dirac
  init에서 0.
- **`cos_dirac`** = `W`와 Dirac 필터의 코사인 유사도 (스케일 불변 → BN 교란에도 견딤).
- **`fn_drift`** = `‖block(h) − h‖ / ‖h‖` — 고정된 probe 배치에서. **헤드라인 지표.**

공정 비교를 위해 세 arm은 동일 seed, 동일 optimizer(SGD+Nesterov, momentum 0.9,
wd 5e-4), 동일 cosine LR schedule, 동일 epoch, 동일 augmentation 스트림을 씁니다. LR만
normalization별로 다릅니다(`none`→0.01, `bn`→0.1) — arm이 아니라 BN 유무에 따른 선택이라
공정성을 해치지 않으며, `lr=0.1`은 BN 없는 plain·identity를 즉시 죽여(정확히 10%) drift와
LR 사망을 구분할 수 없게 만들기 때문입니다.

### 1.4 실험 결과

**설정**: CIFAR-10, 깊이 {20, 56, 110} × norm {none, bn}, 30 epoch, seed 42.
아래 수치는 최종 test accuracy(%)입니다.

| depth | \| | plain (none) | identity (none) | resnet (none) | \| | plain (bn) | identity (bn) | resnet (bn) |
|---:|---|---:|---:|---:|---|---:|---:|---:|
| 20  | \| | 78.5 | 76.2 | **84.9** | \| | 89.2 | 83.3 | **90.4** |
| 56  | \| | **10.0** | 63.5 | **86.8** | \| | 68.4 | 75.5 | **92.4** |
| 110 | \| | **10.0** | **10.0** | **83.1** | \| | 10.2 | 28.1 | **92.3** |

#### 1.4.1 깊이에 따른 정확도

![깊이에 따른 정확도](assets/acc_vs_depth.png)

- **plain**: 깊어지면 무너집니다. `norm=none`에선 깊이 56부터 이미 우연 수준(10%),
  `bn`에서도 110에서 붕괴. 가설 1 확인.
- **resnet**: 깊이 20→110에서 `none` 84.9→83.1%, `bn` 90.4→92.3%로 **거의 평평**. 오히려
  깊을수록 좋아지기도 합니다. 가설 3 확인.
- **identity**: 정확히 **plain과 resnet 사이**입니다. plain이 죽는 깊이 56(`none`)에서
  63.5%로 **살아있지만**, 깊이 110에선 결국 무너집니다(10%). **구조가 plain과 완전히 같고
  초기화만 다른데** 깊이 56에서 10%→63.5%로 갈린다는 것이 이 실험의 핵심입니다 — Dirac
  초기화 하나가 죽은 망을 살립니다. 하지만 그것만으론 깊이 110을 못 버팁니다. 가설 2 확인.

#### 1.4.2 identity drift 궤적

![drift 궤적](assets/drift_trajectory.png)

세로축은 `‖block(h) − h‖/‖h‖`(symlog, 진짜 0을 그대로 표시). identity와 resnet은 epoch 0에서
**정확히 0**에서 출발합니다 — 같은 함수입니다. 이후:

- 첫 epoch에서 둘 다 항등사상을 떠나지만, **identity가 항상 더 크고 더 빠르게** drift합니다.
- 최종 drift는 모든 깊이에서 **plain > identity > resnet** 순서로 정렬됩니다:

  | depth | plain | identity | resnet |
  |---:|---:|---:|---:|
  | 20  | 1.79 | 1.03 | 0.64 |
  | 56  | 1.10 | 0.60 | 0.23 |
  | 110 | 1.12 | 0.48 | 0.14 |

- 이 drift 순서가 정확도 순서와 그대로 일치합니다. 즉 **뒤처짐은 drift의 결과**입니다.
  깊이 20에서 identity가 resnet에 뒤지는 과정을 epoch별로 보면(초반엔 근접, 학습이 길어질수록
  drift가 커지며 격차 확대) 가설 2의 메커니즘이 그대로 드러납니다.
- resnet은 깊을수록 블록당 drift가 **작아집니다**(0.64→0.14). 블록 수가 많으니 각 블록이
  덜 움직여도 되기 때문이며, 이것이 깊은 resnet이 안정적인 이유입니다.

#### 1.4.3 항등사상은 어디서 먼저 깨지나

![drift 히트맵](assets/drift_heatmap.png)

identity arm의 `w_drift`를 (레이어 × epoch)로 그린 히트맵(`norm=none`, 파란 선 = stage
전환). 항등사상은 **입력 쪽 얕은 레이어에서 먼저·가장 크게** 깨집니다. 깊이가 커질수록
레이어당 drift는 작고 균일해지지만(깊이 110은 색이 옅음), 110개 레이어에 걸쳐 누적되면
그마저도 망을 무너뜨리기에 충분합니다 — 정확도가 10%인 이유입니다.

#### 1.4.4 해석

- **항등사상에서 "출발"하는 것만으론 부족합니다.** identity와 resnet은 같은 함수에서
  출발하지만, 붙잡아 주는 구조가 없는 identity는 학습 중 항등사상에서 밀려나고 깊이 110에서
  결국 plain처럼 무너집니다.
- **skip connection의 본질은 좋은 초기화가 아니라 재매개화**입니다. `y = x + F(x)`는 매
  스텝 항등 경로를 **구조적으로** 유지시켜, 블록이 항등사상 근처에 머무는 것을 저렴하게
  만듭니다. identity 초기화는 시작점만 같게 할 뿐 이 성질이 없습니다.
- identity arm은 그 사이의 **깔끔한 중간 지대**를 보여줍니다 — 죽은 plain을 되살릴 만큼은
  좋지만, 깊이가 주는 drift 압력을 버틸 만큼은 아닙니다.

> **참고 (BN 대조군)**: `bn`에서도 순위는 같습니다(resnet ≫ identity > plain, 깊이 110).
> 다만 BN이 conv 스케일에 불변이라 weight 지표(`w_drift`)는 신뢰할 수 없고(스케일이 줄어
> 부풀려짐), `cos_dirac`·`fn_drift`를 봐야 합니다. 또 `plain-110 (bn)`은 함수공간 drift가
> 폭발(epoch 1에서 666까지)하는데, 이는 BN 없는 깊은 plain 망의 불안정을 보여주는 별개의
> 현상입니다.

## 2. 실행 / 재현

### 2.1 설치

```bash
cd 06_identity_vs_skip
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> **주의 (numpy 버전)**: `requirements.txt`는 `numpy<2`를 고정합니다. torch 2.2 계열 wheel은
> numpy 1.x ABI로 빌드되어, numpy≥2 환경에선 `torch`·`matplotlib` 임포트가
> `RuntimeError: Numpy is not available`로 실패합니다. 별도 venv를 쓰거나 기존 환경이라면
> `pip install "numpy<2"`가 필요합니다.

> **주의 (CIFAR-10 다운로드)**: torchvision 기본 소스(`cs.toronto.edu`)가 종종 수 KB/s로
> 스로틀됩니다. 느리면 미러(예: HuggingFace `uoft-cs/cifar10`)에서 받아
> `data/cifar10_tensors.pt`(정규화된 텐서 캐시)로 저장해두면 [`src/data.py`](src/data.py)가
> 이를 우선 사용합니다.

### 2.2 실행

```bash
# 파이프라인 스모크 테스트 (깊이 20, 2 epoch, 5k장, 약 10초)
python main.py --smoke

# 전체 실험 (깊이 20/56/110 × norm none/bn × 30 epoch)
python main.py

# 일부만
python main.py --depths 20 56 --norms none --epochs 20
python main.py --arms plain identity --depths 110   # plain vs identity 직접 비교
```

주요 옵션: `--depths`(각 `6n+2`), `--arms`, `--norms`, `--epochs`, `--lr`(기본은 norm별
자동), `--seed`, `--device`, `--no-residual-zero-init`(resnet도 항등사상에서 출발하지 않게).

### 2.3 결과물

`results/`에 저장됩니다(gitignore). README의 그림은 `assets/`에 복사한 것입니다.

- `accuracy_curves.png` — epoch별 test accuracy (색=arm, 선=깊이)
- `acc_vs_depth.png` — 깊이별 최종 정확도, arm별 선
- `drift_trajectory.png` — epoch별 평균 `fn_drift` (symlog)
- `drift_heatmap.png`, `drift_heatmap_bn.png` — identity arm의 (레이어 × epoch) `w_drift`
- `drift_weights.csv`, `drift_function.csv` — 레이어별 원시 drift 로그
- `results.csv`, `history.json` — arm별 정확도·drift 요약

### 2.4 디렉터리 구조

```
06_identity_vs_skip/
├── main.py                 # 진입점, 깊이·norm 스윕
├── requirements.txt
├── README.md
├── assets/                 # README용 그림 (커밋됨)
└── src/
    ├── models.py           # PlainBlock / ResidualBlock, 공통 backbone
    ├── init.py             # kaiming / dirac 초기화, residual zero-init
    ├── data.py             # CIFAR-10 인메모리 + GPU augmentation
    ├── drift.py            # w_drift / cos_dirac / fn_drift 로깅
    ├── engine.py           # 학습 루프, arm 정의, init 검증
    └── report.py           # 요약·플롯
```
