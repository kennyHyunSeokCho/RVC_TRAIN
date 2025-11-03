### Runpod 학습 전용 폴더 안내

이 폴더는 Applio 프로젝트에서 학습에 필요한 최소 구성만 모아 Runpod GPU 환경에서 빠르게 학습을 실행하기 위한 전용 런처입니다.

#### 구성 파일
- `train_entry.py`: 전처리 → 특성 추출 → 학습 → (선택) 인덱스 생성까지 한 번에 실행하는 엔트리.
- `config.example.yaml`: 실행에 필요한 주요 파라미터 샘플 설정.
- `requirements.txt`: 학습/전처리에 필요한 최소 패키지 정의. PyTorch는 별도 인덱스로 설치 권장.
- `start.sh`: 의존성 설치 후 `train_entry.py` 실행 스크립트.

#### 사용 방법 (Runpod/Colab 터미널 기준)
1) 저장소를 Pod에 가져옵니다. 작업 디렉토리 루트가 프로젝트 루트여야 합니다.
2) 설정 파일을 복사/수정합니다.
```
cp runpod_train/config.example.yaml runpod_train/config.yaml
# config.yaml의 dataset_path, model_name 등 수정
```
3) 설치 및 실행
```
bash runpod_train/start.sh --config runpod_train/config.yaml
```

### API 서버 모드 (FastAPI, 기본 8000)
```
bash runpod_train/start.sh --config runpod_train/config.yaml --api --host 0.0.0.0 --port 8000
```
엔드포인트:
- GET /health
- POST /train { uid, s3_download, s3_upload, delete_after_upload, gpu_ids?, sample_rate? }
- GET /jobs/{job_id}

최소 바디 예시(UID만):
```
curl -X POST http://<RUNPOD_HOST>:8000/train \
  -H 'Content-Type: application/json' \
  -d '{"uid":"123456"}'
```

로컬에서 호출 예시:
```
curl -X POST http://<RUNPOD_HOST>:8000/train \
  -H 'Content-Type: application/json' \
  -d '{"uid":"123456","s3_download":true,"s3_upload":true,"delete_after_upload":true}'
```

### 타 프로젝트에서 Runpod에 연결하기 (주소 예: `n7f2zix4pkmdgk`)
- 서버는 위의 API 모드로 실행되어 있어야 합니다.
- 접속 URL 형식(둘 중 하나 사용):
  - 프록시 URL: `https://n7f2zix4pkmdgk-8000.proxy.runpod.net`
  - 퍼블릭 IP/도메인: `http://<PUBLIC_IP_OR_DOMAIN>:8000`

요청 예시
- 헬스체크
```
curl -s https://n7f2zix4pkmdgk-8000.proxy.runpod.net/health
```

- 학습 시작(UID 단건)
```
curl -X POST https://n7f2zix4pkmdgk-8000.proxy.runpod.net/train \
  -H 'Content-Type: application/json' \
  -d '{"uid":"test","s3_download":true,"s3_upload":true,"delete_after_upload":true}'
# 응답: { "job_id": "<id>", "status": "queued" }
```

- 작업 상태 조회
```
curl -s https://n7f2zix4pkmdgk-8000.proxy.runpod.net/jobs/<job_id>
```

파이썬(requests) 예시
```
import requests

BASE = "https://n7f2zix4pkmdgk-8000.proxy.runpod.net"
r = requests.post(f"{BASE}/train", json={
  "uid": "test",
  "s3_download": True,
  "s3_upload": True,
  "delete_after_upload": True
})
job_id = r.json()["job_id"]
print("job_id=", job_id)
status = requests.get(f"{BASE}/jobs/{job_id}").json()
print(status)
```

Node(axios) 예시
```
import axios from 'axios';
const BASE = 'https://n7f2zix4pkmdgk-8000.proxy.runpod.net';
const { data } = await axios.post(`${BASE}/train`, {
  uid: 'test', s3_download: true, s3_upload: true, delete_after_upload: true,
});
const jobId = data.job_id;
const status = await axios.get(`${BASE}/jobs/${jobId}`);
console.log(status.data);
```

주의사항
- 프록시 URL은 포트가 포함됩니다(`-8000`). 포트를 변경했다면 `-<PORT>.proxy.runpod.net` 형태로 바꾸세요.
- S3 관련 환경변수(.env)는 서버 측에 설정되어 있어야 하며, 클라이언트는 UID만 보내면 됩니다.

추가 인자(설정 파일 값 덮어쓰기) 예시:
```
python runpod_train/train_entry.py \
  --config runpod_train/config.yaml \
  --model_name my_model \
  --dataset_path /workspace/dataset \
  --gpu_ids 0-1 \
  --skip_index false
```

### S3 연동 (UID 단건 학습 파이프라인)
- 환경변수 설정 (예시):
```
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_DEFAULT_REGION=ap-southeast-2
export S3_BUCKET_NAME=vtubervoice
export S3_DATA_PREFIX=voice_blend/uploads/
export S3_MODELS_PREFIX=voice_blend/models/
```

- 실행 (uid 기준 데이터 다운로드 → 전처리 → 추출 → 학습 → 인덱스 → 산출물 업로드):
```
python runpod_train/train_entry.py \
  --config runpod_train/config.yaml \
  --uid 123456 \
  --s3_download true \
  --s3_upload true
```

- 전제
  - 데이터: s3://$S3_BUCKET_NAME/$S3_DATA_PREFIX/uid/uid.wav (혹은 uid 폴더 내 오디오 일괄)
  - 결과: s3://$S3_BUCKET_NAME/$S3_MODELS_PREFIX/uid/uid.pth, uid.index
  - 로컬 데이터셋 경로는 자동으로 /workspace/dataset/uid 또는 /content/dataset/uid에 내려받습니다.
  - 모델명은 기본적으로 uid를 사용하며, 인덱스 파일은 자동으로 uid.index로 생성됩니다.
  - Epoch는 런처에서 항상 500으로 고정됩니다.
  - 업로드 완료 후 디스크 절약을 위해 해당 uid 데이터셋과 로그 디렉토리를 자동 삭제합니다. (비활성화하려면 --delete_after_upload false)

#### 주의사항
- Runpod은 PyTorch가 기본 설치되어 있습니다. `start.sh`에서는 PyTorch를 추가 설치하지 않습니다.
- Colab/Runpod 경로 지원: 다음 우선순위로 경로를 자동 탐지합니다.
  - 데이터셋: `APPLIO_DATASET_PATH`(env) → `/workspace/dataset` → `/content/dataset` → `./dataset`
  - 로그: `/workspace/Applio/logs` → `/content/Applio/logs` → `./logs`
- 전처리/추출 단계는 입력 데이터가 많을수록 시간이 오래 걸립니다. 이미 완료된 경우 자동으로 스킵되도록 구현되어 있습니다.
- 학습 로그와 결과는 상기 로그 경로의 `/<model_name>/` 폴더에 저장됩니다.
 - 샘플레이트는 런처에서 항상 48000 Hz로 강제 설정됩니다.


bash runpod_train/start.sh --config runpod_train/config.yaml \
  --uid 123456 --s3_download true --s3_upload true
# 필요 시 삭제 비활성화: --delete_after_upload false

