import os
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Optional, Dict

from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel, Field


# 전역 작업 상태 저장소 (간단 구현)
jobs_lock = threading.Lock()
jobs: Dict[str, Dict] = {}


def _project_root() -> Path:
    # 프로젝트 루트 경로 반환 (이 파일의 상위 상위 디렉토리)
    return Path(__file__).resolve().parents[1]


def _run_training_job(job_id: str, args: Dict[str, Optional[str]]):
    """
    백그라운드에서 학습 파이프라인을 서브프로세스로 실행한다.
    - train_entry.py를 직접 호출하여 UID 단건 파이프라인 수행
    """
    project_root = _project_root()

    # .env 로드 (start.sh가 보통 처리하지만, 서버 단독 실행 대비)
    env_file = project_root / "runpod_train" / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if not line or line.strip().startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))

    cmd = [
        os.fspath(Path(os.environ.get("PYTHON_BIN", "python"))),
        os.fspath(project_root / "runpod_train" / "train_entry.py"),
        "--config",
        os.fspath(project_root / "runpod_train" / "config.yaml"),
    ]

    # 필수 인자/옵션 구성
    if args.get("uid"):
        cmd += ["--uid", str(args["uid"]) ]
    if args.get("s3_download") is not None:
        cmd += ["--s3_download", str(args["s3_download"]).lower()]
    if args.get("s3_upload") is not None:
        cmd += ["--s3_upload", str(args["s3_upload"]).lower()]
    if args.get("delete_after_upload") is not None:
        cmd += ["--delete_after_upload", str(args["delete_after_upload"]).lower()]
    if args.get("gpu_ids"):
        cmd += ["--gpu_ids", str(args["gpu_ids"]) ]
    if args.get("sample_rate"):
        cmd += ["--sample_rate", str(args["sample_rate"]) ]

    # 서브프로세스 실행
    with jobs_lock:
        jobs[job_id]["status"] = "running"
        jobs[job_id]["command"] = " ".join(cmd)

    try:
        proc = subprocess.run(cmd, cwd=os.fspath(project_root), capture_output=True, text=True)
        with jobs_lock:
            jobs[job_id]["returncode"] = proc.returncode
            jobs[job_id]["stdout"] = proc.stdout[-10000:]
            jobs[job_id]["stderr"] = proc.stderr[-10000:]
            jobs[job_id]["status"] = "completed" if proc.returncode == 0 else "failed"
    except Exception as exc:
        with jobs_lock:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = str(exc)


class TrainRequest(BaseModel):
    # 학습 요청 바디
    uid: str = Field(..., description="S3에서 사용할 UID")
    s3_download: bool = Field(True, description="S3에서 데이터 다운로드 수행 여부")
    s3_upload: bool = Field(True, description="완료 후 산출물 업로드 수행 여부")
    delete_after_upload: bool = Field(True, description="업로드 후 로컬 정리 여부")
    gpu_ids: Optional[str] = Field(None, description="GPU ID 문자열 (예: '0-1')")
    sample_rate: Optional[int] = Field(None, description="샘플레이트 덮어쓰기 (예: 40000)")


app = FastAPI(title="Applio Runpod Trainer API", version="1.0.0")


@app.get("/health")
def health():
    # 헬스 체크
    return {"status": "ok"}


@app.post("/train")
def start_train(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    UID 단건 학습을 시작한다.
    - 비동기 실행: job_id 반환
    """
    job_id = uuid.uuid4().hex
    with jobs_lock:
        jobs[job_id] = {"status": "queued"}
    background_tasks.add_task(
        _run_training_job,
        job_id,
        {
            "uid": req.uid,
            "s3_download": req.s3_download,
            "s3_upload": req.s3_upload,
            "delete_after_upload": req.delete_after_upload,
            "gpu_ids": req.gpu_ids,
            "sample_rate": req.sample_rate,
        },
    )
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        info = jobs.get(job_id)
    if not info:
        return {"error": "not_found"}
    return info


