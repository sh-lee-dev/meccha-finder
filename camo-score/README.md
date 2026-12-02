
# 🦎 MECCHA FINDER - YOLO Detection Model

## 1. 프로젝트 소개

메챠 카멜레온(MECCHA CHAMELEON) 게임에서
배경에 위장한 카멜레온 캐릭터를 탐지하기 위한
YOLO26n 기반 객체 탐지 모델입니다.

게임 스크린샷을 입력받아 캐릭터의 위치와
탐지 신뢰도를 반환하며, OpenCV 기반 위장 점수
산출 모듈 및 UI와 연동하는 것을 목적으로 합니다.

### 주요 기능

- 게임 스크린샷 기반 카멜레온 탐지
- Bounding Box 좌표 추출
- 탐지 Confidence 반환
- GPU 및 CPU 추론 지원
- 위장 점수 산출 모듈 연동
- 사전 학습된 모델을 활용한 즉시 추론

## 2. 개발 환경

| 항목 | 버전 및 사양 |
|---|---|
| Language | Python 3.11 |
| Model | YOLO26n |
| Framework | Ultralytics 8.4.225 |
| PyTorch | 2.14.1+cu126 |
| CUDA | 12.6 |
| GPU | NVIDIA RTX 3060 12GB |
| IDE | Visual Studio Code |
| Environment | Anaconda, Jupyter Notebook |

## 3. 데이터셋 구성

실제 메챠 카멜레온 게임 스크린샷을 기반으로
객체 탐지 데이터셋을 구성하였습니다.

| Dataset | Images |
|---|---:|
| Train | 106 |
| Validation | 12 |
| Test | 10 |
| Total | 128 |

### 클래스 정보

- Class ID: 0
- Class Name: chameleon
- Task: Object Detection
- Annotation Format: YOLO Bounding Box

라벨 형식:

```text
class_id x_center y_center width height
```

Bounding Box 좌표는 0~1 사이의 값으로
정규화되어 있습니다.

## 4. 모델 학습 설정

| Parameter | Value |
|---|---|
| Base Model | yolo26n.pt |
| Epochs | 100 |
| Actual Epochs | 62 |
| Best Epoch | 42 |
| Patience | 20 |
| Image Size | 960 |
| Batch Size | 4 |
| Optimizer | Auto (AdamW) |
| Rect | False |
| Multi-scale | 0.0 |
| Seed | 42 |

Early Stopping을 적용하여 검증 성능이
개선되지 않을 경우 학습을 조기 종료하였습니다.

최적의 검증 성능을 기록한 best.pt를
최종 모델 가중치로 사용합니다.

## 5. 모델 성능 평가

### Final Test Performance

학습 해상도와 동일한 imgsz=960에서
Test 데이터셋을 평가한 결과입니다.

| Metric | Score |
|---|---:|
| Precision | 85.57% |
| Recall | 59.39% |
| F1-Score | 70.12% |
| mAP50 | 66.53% |
| mAP50-95 | 36.75% |
| Inference Time | 19.55 ms/image |

### Resolution Comparison

동일한 모델에 대해 입력 해상도별
탐지 성능을 비교하였습니다.

| Image Size | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 640 | 87.98% | 73.47% | 89.57% | 60.32% |
| 960 | 85.57% | 59.39% | 66.53% | 36.75% |
| 1280 | 46.55% | 40.00% | 42.11% | 27.09% |
| 1920 | 15.59% | 20.00% | 14.77% | 9.31% |

해상도 비교 실험에서 imgsz=640이
가장 높은 탐지 성능을 기록하였습니다.

따라서 실제 추론 시 기본 입력 해상도를
640으로 설정하는 것을 권장합니다.

단, 동일한 Test 데이터셋을 사용한 해상도
비교 실험이므로 추가적인 독립 검증이 필요합니다.

## 6. Installation

### 6.1 Clone Repository

```bash
git clone https://github.com/sh-lee-dev/meccha-finder.git
cd meccha-finder
```

### 6.2 Create Virtual Environment

```bash
conda create -n meccha-yolo python=3.11 -y
conda activate meccha-yolo
```

### 6.3 Install Dependencies

```bash
python -m pip install -r requirements.txt
```

GPU 사용 시 NVIDIA 드라이버와 호환되는
CUDA 지원 PyTorch 설치가 필요합니다.

PyTorch 공식 설치 안내:

https://pytorch.org/get-started/locally/

### 6.4 Register Jupyter Kernel (Optional)

```bash
python -m ipykernel install --user --name meccha-yolo --display-name "Python (meccha-yolo)"
```

## 7. Download Model Weights

학습된 모델 가중치는 GitHub Release를
통해 별도로 제공합니다.

[Download Model](https://github.com/sh-lee-dev/meccha-finder/releases)

1. GitHub Release 페이지로 이동합니다.
2. meccha_best.pt 파일을 다운로드합니다.
3. 프로젝트 루트에 models 폴더를 생성합니다.
4. 다운로드한 모델을 해당 폴더에 저장합니다.

```text
meccha-finder/
├── models/
│   └── meccha_best.pt
├── meccha_yolo_setup.ipynb
├── requirements.txt
└── README.md
```

모델을 사용하는 경우 별도의 재학습은
필요하지 않습니다.

## 8. Model Inference

프로젝트 루트에서 다음 코드를 실행합니다.
이미지 경로는 실제 파일 위치로 변경합니다.

```python
from ultralytics import YOLO
import torch

model = YOLO("models/meccha_best.pt")

device = 0 if torch.cuda.is_available() else "cpu"

results = model.predict(
    source="samples/test.png",
    imgsz=640,
    conf=0.1,
    device=device,
    verbose=False
)

results[0].show()
```

## 9. Detection Output

탐지 결과에서 Bounding Box와 Confidence를
추출할 수 있습니다.

```python
detections = []

for box in results[0].boxes:
    detections.append({
        "class_id": int(box.cls.item()),
        "class_name": "chameleon",
        "bbox": box.xyxy[0].tolist(),
        "confidence": float(box.conf.item())
    })

print(detections)
```

출력 형식 예시:

```json
[
    {
        "class_id": 0,
        "class_name": "chameleon",
        "bbox": [201.73, 199.36, 280.33, 273.43],
        "confidence": 0.8071
    }
]
```

- bbox: 원본 이미지 기준 픽셀 좌표
- bbox format: [x1, y1, x2, y2]
- confidence: 객체 탐지 신뢰도
- 탐지 실패 시 빈 리스트 반환

Confidence는 위장 점수와 동일하지 않으며,
위장 점수는 별도의 OpenCV 분석 모듈에서
계산합니다.

## 10. System Architecture

```mermaid
flowchart TD
    A[Game Screenshot] --> B[YOLO26n Detection]
    B --> C[Bounding Box]
    B --> D[Confidence]
    C --> E[OpenCV Camouflage Analysis]
    A --> E
    E --> F[Camouflage Score]
    F --> G[Result UI]
    D --> G
```

## 11. Training Notebook

meccha_yolo_setup.ipynb에는 다음 과정이
포함되어 있습니다.

- Python 및 CUDA 환경 확인
- 데이터셋 및 라벨 검수
- YOLO26n Fine-tuning
- Validation 성능 평가
- 입력 해상도별 성능 비교
- 최종 Test 성능 평가

모델 추론만 필요한 경우 학습 노트북 전체를
실행할 필요가 없습니다.

재학습 시에는 별도의 데이터셋 및
data.yaml 설정 파일이 필요합니다.

## 12. Limitations

- 제한된 학습 데이터셋
- 고난도 위장 캐릭터 미탐지 가능성
- 새로운 게임 환경에서의 성능 저하 가능성
- Bounding Box 위치 오차
- 픽셀 단위 Segmentation Mask 미지원
- 적은 Test 데이터 수에 따른 평가 한계

## 13. Future Improvements

- 다양한 위장 난이도의 데이터셋 확보
- 새로운 게임 맵 및 환경 추가 학습
- Multi-scale Training 실험
- Tiled Inference 적용
- 객체 탐지 및 영역 추출 정확도 개선

## 14. License & References

프로젝트 및 모델 사용 시 해당 라이선스
조건을 준수해야 합니다.

- Ultralytics YOLO
  https://github.com/ultralytics/ultralytics

- Ultralytics Documentation
  https://docs.ultralytics.com/

- PyTorch
  https://pytorch.org/

- OpenCV
  https://opencv.org/

본 프로젝트는 교육 목적의 오픈소스 SW
프로그래밍 프로젝트로 개발되었습니다.
