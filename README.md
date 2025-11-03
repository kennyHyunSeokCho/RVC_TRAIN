## Runpod에서 프로젝트 가져오기

아래 명령어로 Runpod 인스턴스에서 프로젝트를 가져올 수 있습니다.

```bash
# 전체 Applio 클론 (권장)
# - 전체 기능을 포함하며, 브랜치 `full-applio`는 깔끔한 새 히스토리입니다.
git clone -b full-applio https://github.com/kennyHyunSeokCho/RVC_TRAIN.git Applio
cd Applio

# (선택) Runpod 학습용 의존성 설치
# - 학습/서버 스크립트용 의존성만 설치합니다.
pip install -r runpod_train/requirements.txt

# (선택) Runpod 학습/서버 스크립트 위치 이동
cd runpod_train
```

용량을 최소화하고 `runpod_train/`만 필요하다면 다음 브랜치를 사용할 수 있습니다.

```bash
# 최소 구성: runpod_train 디렉토리만 포함된 브랜치
git clone -b bootstrap-clean https://github.com/kennyHyunSeokCho/RVC_TRAIN.git runpod_train_only
cd runpod_train_only
pip install -r requirements.txt
```
