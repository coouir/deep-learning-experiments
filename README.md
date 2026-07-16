# Deep Learning Experiments

딥러닝을 공부하며 떠오른 질문들을 작은 실험으로 확인해보는 저장소입니다.

## 목차

1. [실험](#1-실험)
2. [Git 컨벤션](#2-git-컨벤션)
   - [2.1 커밋 메시지 규칙](#21-커밋-메시지-규칙)
   - [2.2 브랜치 전략](#22-브랜치-전략)
   - [2.3 작업 흐름 예시](#23-작업-흐름-예시)

---

## 1. 실험

| # | 실험 | 설명 |
|---|------|------|
| 01 | [픽셀 셔플 (MLP vs CNN)](01_pixel_shuffle_mlp_vs_cnn/README.md) | 고정 픽셀 셔플이 MLP와 CNN에 주는 영향 비교 (MNIST) |
| 02 | [배치 사이즈와 2의 제곱](02_batch_size_pow2/README.md) | 배치 사이즈를 2의 제곱으로 잡는 이유를 처리량으로 검증 (MNIST) |
| 03 | [Dropout과 오토인코더](03_dropout_autoencoder/README.md) | 오토인코더에서 Dropout의 과적합 억제 효과 검증 (MNIST) |
| 04 | [Degradation과 ResNet](04_degradation_resnet/README.md) | 깊은 plain 망의 degradation·gradient 분석, residual의 해결과 그 이유를 loss landscape로 시각화 (CIFAR-10) |
| 05 | [CNN Feature Map 시각화](05_cnn_feature_maps/README.md) | 3-conv CNN의 층별 feature map과 최종 층 합산 반응 맵 시각화 (CIFAR-10) |
| 06 | [Identity 초기화 vs Skip Connection](06_identity_vs_skip/README.md) | 구조가 같고 초기화만 다른 plain·identity와 resnet 비교로, 항등사상 "출발"만으론 부족하고 skip의 재매개화가 본질임을 identity-drift 로깅으로 확인 (CIFAR-10) |

---

## 2. Git 컨벤션

### 2.1 커밋 메시지 규칙

```
<type>: <subject>

<body>
```

- **subject**: 50자 이내, 명령형, 마침표 없음 (예: `add pixel shuffle dataset`)
- **body**: 무엇을·왜 했는지 (어떻게는 코드가 설명) — 제목과 한 줄 비우고 작성

**type 종류**

| type    | 설명                                       |
| ------- | ------------------------------------------ |
| `exp`   | 새로운 실험·기능 추가, 실험 수행·결과 기록  |
| `fix`   | 버그 수정                                   |
| `docs`  | 문서 (README, 주석)                        |
| `chore` | 설정·패키지 등 기타 (.gitignore 등)        |

---

### 2.2 브랜치 전략

```
main                       # 안정 버전 (정리된 실험·문서)
└── exp/<번호>-<주제>       # 실험별 작업 브랜치
    예) exp/01-pixel-shuffle
        exp/02-batch-size
        exp/03-feature-map
```

- 실험 단위로 브랜치를 만들고, 완료되면 `main` 으로 병합(PR 권장)
- 작업이 끝나면 관련 문서를 업데이트한 뒤 병합

---

### 2.3 작업 흐름 예시

```bash
git switch -c exp/01-pixel-shuffle      # 실험 브랜치 생성
# ... 작업 ...
git add .
git commit -m "exp: add MLP/CNN models for shuffle comparison"
git push -u origin exp/01-pixel-shuffle  # PR 생성 후 main에 병합
```
