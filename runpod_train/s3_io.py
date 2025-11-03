import os
import mimetypes
from pathlib import Path
from typing import Iterable, List

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError


def _get_s3_client():
    # 환경변수 기반 S3 클라이언트 생성
    aws_access_key_id = os.environ.get("AWS_ACCESS_KEY_ID")
    aws_secret_access_key = os.environ.get("AWS_SECRET_ACCESS_KEY")
    region = os.environ.get("AWS_DEFAULT_REGION", "ap-southeast-2")

    session = boto3.session.Session(
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        region_name=region,
    )
    return session.client("s3", config=BotoConfig(signature_version="s3v4"))


def _ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def list_objects(bucket: str, prefix: str) -> List[dict]:
    s3 = _get_s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    results = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []) or []:
            if obj.get("Key", "").endswith("/"):
                continue
            results.append(obj)
    return results


def object_exists(bucket: str, key: str) -> bool:
    s3 = _get_s3_client()
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404 or e.response.get("Error", {}).get("Code") in {"404", "NoSuchKey"}:
            return False
        raise


def download_objects(bucket: str, keys: Iterable[str], dest_dir: Path):
    s3 = _get_s3_client()
    dest_dir.mkdir(parents=True, exist_ok=True)
    for key in keys:
        local_path = dest_dir / Path(key).name
        _ensure_parent(local_path)
        s3.download_file(bucket, key, str(local_path))


def upload_file(bucket: str, key: str, local_path: Path):
    s3 = _get_s3_client()
    content_type, _ = mimetypes.guess_type(str(local_path))
    extra = {"ACL": "private"}
    if content_type:
        extra["ContentType"] = content_type
    s3.upload_file(str(local_path), bucket, key, ExtraArgs=extra)


def download_uid_dataset(uid: str, dataset_dir: Path) -> List[Path]:
    # uid 하위 모든 오디오를 내려받음 (wav/mp3/flac 등)
    bucket = os.environ.get("S3_BUCKET_NAME")
    data_prefix = os.environ.get("S3_DATA_PREFIX", "")
    if not bucket or not data_prefix:
        raise RuntimeError("S3_BUCKET_NAME / S3_DATA_PREFIX 환경변수가 필요합니다.")

    base = data_prefix.rstrip("/")
    # base가 .../uploads 로 끝나면 업로드 없는 루트도 함께 시도
    roots = [base]
    if base.endswith("/uploads"):
        roots.append(base[: -len("/uploads")])
    # 다양한 레이아웃 지원: 
    # 1) {base}/uploads/{uid}/...
    # 2) {base}/{uid}/uploads/...
    # 3) {base}/{uid}/...
    candidate_prefixes = []
    for root in roots:
        candidate_prefixes.extend(
            [
                f"{root}/uploads/{uid}/",
                f"{root}/{uid}/uploads/",
                f"{root}/{uid}/",
            ]
        )

    objs = []
    chosen_prefix = None
    for pfx in candidate_prefixes:
        objs = list_objects(bucket, pfx)
        if objs:
            chosen_prefix = pfx
            break
    if not objs:
        # 단일 파일 후보도 모두 확인
        for pfx in candidate_prefixes:
            candidate = f"{pfx}{uid}.wav"
            if object_exists(bucket, candidate):
                objs = [{"Key": candidate}]
                chosen_prefix = pfx
                break
    if not objs:
        layout_hint = " or ".join([f"s3://{bucket}/{pfx}" for pfx in candidate_prefixes])
        raise FileNotFoundError(
            f"S3 오브젝트가 없습니다: {layout_hint} (또는 각 경로의 {uid}.wav).\n"
            f"현재 S3_BUCKET_NAME={bucket}, S3_DATA_PREFIX={data_prefix}."
        )

    audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    keys = [o["Key"] for o in objs if Path(o["Key"]).suffix.lower() in audio_exts]
    if not keys:
        # 확장자 필터 결과가 없으면 전부 받기
        keys = [o["Key"] for o in objs]

    download_objects(bucket, keys, dataset_dir)
    return [dataset_dir / Path(k).name for k in keys]


def upload_artifacts(uid: str, exp_dir: Path):
    bucket = os.environ.get("S3_BUCKET_NAME")
    models_prefix = os.environ.get("S3_MODELS_PREFIX", "")
    if not bucket or not models_prefix:
        raise RuntimeError("S3_BUCKET_NAME / S3_MODELS_PREFIX 환경변수가 필요합니다.")

    # 업로드 파일 확장자: ARTIFACT_EXTS 환경변수(.pth,.index 형태)로 제어
    exts_env = os.environ.get("ARTIFACT_EXTS", ".pth,.index")
    exts = [e.strip() for e in exts_env.split(",") if e.strip()]
    candidates = [exp_dir / f"{uid}{ext}" for ext in exts]
    for path in candidates:
        if path.exists():
            key = f"{models_prefix.rstrip('/')}/{uid}/{path.name}"
            upload_file(bucket, key, path)

