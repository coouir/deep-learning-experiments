# Deep Learning Experiments

딥러닝을 공부하며 떠오른 질문들을 작은 실험으로 확인해보는 저장소입니다.

## 목차

1. [Git 컨벤션](#1-git-컨벤션)
   - [1.1 커밋 메시지 규칙](#11-커밋-메시지-규칙)
   - [1.2 브랜치 전략](#12-브랜치-전략)
   - [1.3 작업 흐름 예시](#13-작업-흐름-예시)

---

## 1. Git 컨벤션

### 1.1 커밋 메시지 규칙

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

### 1.2 브랜치 전략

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

### 1.3 작업 흐름 예시

```bash
git switch -c exp/01-pixel-shuffle      # 실험 브랜치 생성
# ... 작업 ...
git add .
git commit -m "exp: add MLP/CNN models for shuffle comparison"
git push -u origin exp/01-pixel-shuffle  # PR 생성 후 main에 병합
```
