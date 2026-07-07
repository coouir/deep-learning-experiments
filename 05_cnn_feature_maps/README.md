# CNN Feature Map 들여다보기 (CIFAR-10)

3개의 conv layer를 가진 CNN으로 CIFAR-10을 분류하도록 학습시킨 뒤, **각 conv layer의
feature map을 전부 시각화**하고, **마지막 conv layer의 feature map을 모두 더해** CNN이
이미지의 어느 부분에 반응했는지 살펴보는 실험입니다.

## 목차

1. [실험](#1-실험)
   - [1.1 실험 개요](#11-실험-개요)
   - [1.2 무엇을 보나](#12-무엇을-보나)
   - [1.3 실험 결과](#13-실험-결과)
     - [1.3.1 층별 feature map](#131-층별-feature-map)
     - [1.3.2 최종 층 반응 맵](#132-최종-층-반응-맵)
     - [1.3.3 해석](#133-해석)
2. [실행 / 재현](#2-실행--재현)
   - [2.1 설치](#21-설치)
   - [2.2 실행](#22-실행)
   - [2.3 결과물](#23-결과물)
   - [2.4 디렉터리 구조](#24-디렉터리-구조)

## 1. 실험

### 1.1 실험 개요

- **모델**: conv-BN-ReLU 블록 3개 (채널 32 → 64 → 128), 각 블록 뒤 2×2 max pool, 마지막에
  linear 분류기. (약 11만 파라미터)
- **데이터**: CIFAR-10 (표준 증강으로 학습).
- **feature map**: 각 블록의 ReLU 직후 활성화를 본다.
  - block 1 → `[32, 32, 32]` (저수준 특징 층: 엣지·색)
  - block 2 → `[64, 16, 16]` (중간 층: 질감·부분)
  - block 3 → `[128, 8, 8]` (고수준 특징 층: 객체적·클래스 구분적)

### 1.2 무엇을 보나

1. **층별 feature map 전체 시각화**: 각 conv layer의 모든 채널을 그리드로 그려, 필터마다
   무엇에 반응하는지, 층이 깊어질수록 어떻게 추상화되는지 관찰한다.
2. **최종 층 반응 맵**: 마지막 conv layer의 모든 feature map을 **채널 방향으로 합산**한다.
   활성화는 ReLU를 거쳐 음수가 없으므로, 합이 큰 위치가 곧 네트워크가 강하게 반응한
   부분이다. 이를 원본 이미지 크기로 확대해 겹쳐, "CNN이 어디를 봤는가"를 확인한다.

### 1.3 실험 결과

**Google Colab T4 GPU (CUDA)**, 20 epoch 기준. 최종 **테스트 정확도 63.84%**.
아래는 `airplane` 샘플(정답 분류)이며, 전체 4개 클래스 결과는 `results/`에 생성됩니다.

#### 1.3.1 층별 feature map

![conv layer 1 feature maps](assets/layer1.png)
![conv layer 2 feature maps](assets/layer2.png)
![conv layer 3 feature maps](assets/layer3.png)

- **layer 1 (32ch, 32×32)**: 비행기 윤곽이 **거의 모든 채널에 조밀하게** 보인다. 채널마다
  엣지·대비·명암을 다르게 잡아낸다 (일부는 반응이 없는 "죽은" 채널).
- **layer 3 (128ch, 8×8)**: 정반대다. **대부분 채널이 비어(활성 0) 있고 소수 채널만**
  낮은 해상도의 추상적 blob으로 반응한다 → 늦은 층일수록 **희소하고 선택적(class-specific)**.

#### 1.3.2 최종 층 반응 맵

마지막 conv layer의 128개 feature map을 채널 방향으로 **모두 합산**해, 원본 크기로 확대·overlay.

![최종 층 반응 맵 — airplane](assets/response.png)
![최종 층 반응 맵 — cat](assets/response_cat.png)

#### 1.3.3 해석

1. **층이 깊어질수록 조밀 → 희소, 구체 → 추상.** layer 1은 엣지·윤곽 같은 국소 패턴을
   거의 모든 채널이 잡는 반면, layer 3은 소수 채널만 반응하는 추상적 표현이다.
2. **반응 맵은 대체로 객체를 향하지만 완벽하진 않다.** `airplane`은 합산 히트맵이 **비행기
   동체 영역**에 집중된다. 반면 `cat`은 객체보다 **아래쪽 고대비 경계**에 강하게 반응한다.
3. **왜 그런가 (한계).** 단순 합산은 "강하게 활성된 곳"을 표시할 뿐, 클래스와의 관련성을
   따지지 않는다. 그래서 엣지·질감 경계처럼 활성이 큰 영역에 끌릴 수 있다. 클래스 기여도로
   채널을 가중하는 **Grad-CAM**을 쓰면 더 깨끗한 "객체 위 반응 맵"을 얻을 수 있다(향후 확장).

> #### 핵심 결론
> 3-conv CNN에서도 **저수준 특징 층은 조밀한 국소 패턴(엣지·윤곽), 고수준 특징 층은 희소·추상적 표현**
> 이라는 계층적 특징 학습이 관찰된다. 최종 층 활성을 모두 더하면 네트워크가 강하게 반응한
> 영역이 드러나며, 대체로(항상은 아님) 객체 위에 놓인다.

## 2. 실행 / 재현

### 2.1 설치

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> 코드가 CUDA → MPS → CPU 순으로 자동 선택합니다. CIFAR-10은 **fast.ai 미러**에서 받아
> `data/cifar10_tensors.pt`로 캐시하므로(`cs.toronto.edu` 스로틀링 회피), 첫 실행 이후엔
> 다운로드가 없습니다.

### 2.2 실행

```bash
python main.py                          # 20 epoch, 클래스별 4장 시각화
python main.py --epochs 30 --num-samples 6
python main.py --device cuda            # Colab T4 등
```

주요 옵션:

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--epochs` | `20` | 학습 epoch 수 |
| `--num-samples` | `4` | 시각화할 이미지 수 (클래스별 1장) |
| `--lr` | `0.1` | 학습률 (SGD, cosine 감소) |
| `--batch-size` | `128` | 배치 크기 |
| `--device` | `auto` | `auto`/`cpu`/`mps`/`cuda` |

### 2.3 결과물

샘플 이미지마다 다음이 저장됩니다 (`<class>_pred-<pred>_...`):

- `..._layer1.png` / `..._layer2.png` / `..._layer3.png` — 각 conv layer의 전체 채널 그리드
- `..._response.png` — 최종 conv layer 합산 반응 맵 (input / heatmap / overlay)

### 2.4 디렉터리 구조

```
05_cnn_feature_maps/
├── main.py                # 학습 + feature map 시각화 (진입점)
├── requirements.txt
├── src/
│   ├── data.py            # CIFAR-10 로딩(fast.ai 미러 캐시) + GPU-side 증강
│   ├── models.py          # 3-conv CNN (feature map 반환)
│   ├── engine.py          # 학습/평가, 시드·디바이스
│   └── visualize.py       # 층별 feature map 그리드 + 최종 층 반응 맵
├── assets/                # README용 그래프 (git 추적)
├── data/                  # CIFAR-10 (gitignore)
└── results/               # 실행 결과물 (gitignore)
```
