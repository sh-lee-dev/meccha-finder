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

## 비용과 주의
- `--max-instances 1`이라 서버가 1대 넘게 늘지 않아요. 요청이 없으면 0대로 줄어 요금이 거의 없어요.
- 오래 쉬다가 첫 접속하면 모델 로딩 때문에 10~30초 걸려요 (콜드 스타트). 발표 직전에 한 번 열어 두기.
- 이미지(약 1~2GB)는 Artifact Registry에 저장돼요. 무료 용량을 넘는 만큼 보관 요금이 조금 나와요.
- 주소를 아는 누구나 사진을 올릴 수 있어요.

## 내리기
```bash
gcloud run services delete meccha-finder --region asia-northeast1
```
Artifact Registry의 `cloud-run-source-deploy` 저장소 이미지도 콘솔에서 지우면 보관 요금이 없어져요.
