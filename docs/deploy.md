# Cloud Run 배포 가이드

서버(`src/api/main.py`)를 Docker 이미지로 만들어 Google Cloud Run에 올려요. 화면과 API가 같은 주소로 열려서 CORS 설정은 필요 없어요.

## 준비 (처음 한 번)
1. Google Cloud 프로젝트 만들기, 결제 계정 연결, **예산 알림** 설정
2. [gcloud CLI](https://cloud.google.com/sdk/docs/install) 설치
3. 레포 최상위에 `best.pt` 넣기 (이미지에 함께 들어가요. Git에는 올라가지 않아요)

```bash
gcloud auth login
gcloud config set project <프로젝트ID>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

## 배포 (레포 최상위에서)
```bash
gcloud run deploy meccha-finder --source . --region asia-northeast1 --allow-unauthenticated --memory 2Gi --cpu 1 --max-instances 1
```
- 처음에 Artifact Registry 저장소를 만들지 물으면 `Y`
- 빌드에 5~10분 걸리고, 끝나면 `Service URL`이 나와요
- `<URL>/api/status`에서 `weights`가 `/app/best.pt`인지 확인

## 파일
| 파일 | 역할 |
|---|---|
| `Dockerfile` | CPU 전용 PyTorch + 서버 실행. Cloud Run이 주는 `PORT`로 실행 |
| `.dockerignore` | 이미지에 넣지 않을 파일 |
| `.gcloudignore` | 업로드에서 뺄 파일. **이 파일이 없으면 `.gitignore`를 따라서 `best.pt`가 빠져요** |

## 운영 방침
**발표 기간에만 운영하고, 발표가 끝나면 내려요.** 계속 켜 두면 이미지 보관 요금이 매달 나와서, 포트폴리오에는 README의 시연 GIF와 로컬 실행 방법을 남겨요.

## 발표 날 설정
청중이 동시에 접속하므로 서버 수를 잠깐 늘려요. 다시 배포하지 않아도 바로 적용돼요.

```bash
# 발표 10분 전: 최대 3대, 1대는 항상 깨어 있게 (첫 접속 지연 없음)
gcloud run services update meccha-finder --region asia-northeast1 --max-instances 3 --min-instances 1

# 발표 끝나고 바로 되돌리기 (안 하면 항상 켜진 1대 요금이 계속 나감)
gcloud run services update meccha-finder --region asia-northeast1 --max-instances 1 --min-instances 0
```

| 설정 | 평소 | 발표 |
|---|---|---|
| `--max-instances` | 1 | 3 (30명 이상이면 5) |
| `--min-instances` | 0 | 1 |

서버 1대(CPU 1개)는 사진을 한 장씩 차례로 처리해서, 20명이 한꺼번에 올리면 마지막 사람은 10초 가까이 기다려요.

## 비용과 주의
- `--max-instances 1`이라 서버가 1대 넘게 늘지 않아요. 요청이 없으면 0대로 줄어 요금이 거의 없어요.
- 오래 쉬다가 첫 접속하면 모델 로딩 때문에 10~30초 걸려요 (콜드 스타트). 발표 직전에 한 번 열어 두기.
- 이미지(약 1~2GB)는 Artifact Registry에 저장돼요. 무료 용량을 넘는 만큼 보관 요금이 조금 나와요.
- 주소를 아는 누구나 사진을 올릴 수 있어요.

## 내리기 (발표 후)
가장 확실한 방법은 프로젝트를 통째로 종료하는 거예요. 서버, 이미지, 업로드된 소스가 모두 멈추고 요금이 끊겨요 (30일 안에는 복구 가능).
```bash
gcloud projects delete meccha-finder
```
프로젝트를 남겨 두고 싶으면 서버와 이미지만 지워요.
```bash
gcloud run services delete meccha-finder --region asia-northeast1
gcloud artifacts repositories delete cloud-run-source-deploy --location asia-northeast1
```
이때 Cloud Storage에 배포용 소스 버킷(`run-sources-...`, `..._cloudbuild`)이 남아 있으면 콘솔에서 같이 지워요.

내린 뒤에는 README 맨 위 표의 데모 행을 지우거나 "발표 기간에 운영"으로 바꿔요.
