import argparse
import os
import sys
import subprocess
import json
from pathlib import Path

import yaml
from glob import glob

from runpod_train.s3_io import download_uid_dataset, upload_artifacts


def add_project_root_to_syspath():
    # 프로젝트 루트 경로를 sys.path에 추가 (내부 모듈 import/실행 경로 안정화)
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root


def load_config(config_path: str) -> dict:
    # YAML 설정 로드
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def bool_as_str(value: bool) -> str:
    # train.py / preprocess.py CLI가 문자열 boolean을 기대하는 인자 대응
    return "True" if bool(value) else "False"


def path_exists_and_nonempty(directory: Path, pattern: str) -> bool:
    # 디렉토리에 특정 패턴 파일이 하나라도 있는지 확인
    return any(directory.glob(pattern))


def resolve_logs_dir(project_root: Path) -> Path:
    # Runpod/Colab 일반 경로 우선 사용 (현재 프로젝트 폴더명 기준)
    project_name = project_root.name
    if Path("/workspace").exists():
        return Path("/workspace") / project_name / "logs"
    if Path("/content").exists():
        return Path("/content") / project_name / "logs"
    return project_root / "logs"


def resolve_dataset_path(cfg: dict, project_root: Path) -> str:
    # 명시 경로 우선, 없으면 대표 경로 자동 탐색
    env_path = os.environ.get("APPLIO_DATASET_PATH")
    candidate_paths = [
        cfg.get("dataset_path"),
        env_path,
        "/workspace/dataset",
        "/content/dataset",
        str(project_root / "dataset"),
    ]
    for p in candidate_paths:
        if p and os.path.isdir(p):
            return p
    # 마지막으로 입력값 그대로 반환 (전처리에서 에러 메시지 안내됨)
    return cfg.get("dataset_path", "")


def resolve_dataset_base_dir(project_root: Path) -> Path:
    # S3 다운로드용 기본 디렉토리 결정
    if Path("/workspace").exists():
        base = Path("/workspace") / "dataset"
    elif Path("/content").exists():
        base = Path("/content") / "dataset"
    else:
        base = project_root / "dataset"
    base.mkdir(parents=True, exist_ok=True)
    return base


def run_preprocess(cfg: dict, project_root: Path, logs_dir: Path, dataset_path: str):
    # 전처리 수행 (이미 완료된 경우 스킵 옵션)
    exp_dir = logs_dir / cfg["model_name"]
    gt_wavs = exp_dir / "sliced_audios"
    wavs16k = exp_dir / "sliced_audios_16k"

    if cfg.get("skip_preprocess_if_exists", True):
        if gt_wavs.exists() and path_exists_and_nonempty(gt_wavs, "*.wav") and wavs16k.exists() and path_exists_and_nonempty(wavs16k, "*.wav"):
            print("[INFO] 전처리 디렉토리가 존재하여 스킵합니다.")
            return

    preprocess_script = project_root / "rvc" / "train" / "preprocess" / "preprocess.py"
    cmd = [
        sys.executable,
        str(preprocess_script),
        str(exp_dir),
        str(dataset_path),
        str(cfg["sample_rate"]),
        str(cfg.get("num_processes", "None")),
        str(cfg.get("cut_preprocess", "Simple")),
        bool_as_str(cfg.get("process_effects", False)),
        bool_as_str(cfg.get("noise_reduction", False)),
        str(cfg.get("reduction_strength", 0.0)),
        str(cfg.get("chunk_len", 3.0)),
        str(cfg.get("overlap_len", 0.3)),
        str(cfg.get("normalization_mode", "post")),
    ]
    print("[INFO] 전처리 실행:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(project_root))


def run_extract(cfg: dict, project_root: Path, logs_dir: Path):
    # F0/임베딩 추출 (이미 완료된 경우 스킵 옵션)
    exp_dir = logs_dir / cfg["model_name"]
    extracted = exp_dir / "extracted"
    f0_dir = exp_dir / "f0"
    f0v_dir = exp_dir / "f0_voiced"

    if cfg.get("skip_extract_if_exists", True):
        if extracted.exists() and path_exists_and_nonempty(extracted, "*.npy") and f0_dir.exists() and path_exists_and_nonempty(f0_dir, "*.npy") and f0v_dir.exists() and path_exists_and_nonempty(f0v_dir, "*.npy"):
            print("[INFO] 추출 결과가 존재하여 스킵합니다.")
            return

    extract_script = project_root / "rvc" / "train" / "extract" / "extract.py"
    cmd = [
        sys.executable,
        str(extract_script),
        str(exp_dir),
        str(cfg.get("f0_method", "rmvpe")),
        str(cfg.get("num_processes", 4)),
        str(cfg.get("gpu_ids", "0")),
        str(cfg["sample_rate"]),
        str(cfg.get("embedder_model", "contentvec")),
        str(cfg.get("embedder_model_custom", "")),
        str(cfg.get("include_mutes", 2)),
    ]
    print("[INFO] 특성 추출 실행:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(project_root))


def run_train(cfg: dict, project_root: Path):
    # 학습 수행 (필요 시 사전학습 가중치 자동 선택 로직은 core.py와 동일하게 train.py 인자로 전달)
    train_script = project_root / "rvc" / "train" / "train.py"

    # pretrained 사용 여부에 따라 pg/pd 선택
    if cfg.get("pretrained", True):
        # 우선 사용자 지정 경로 사용, 없으면 selector 사용
        pretrain_g = cfg.get("pretrain_g_path")
        pretrain_d = cfg.get("pretrain_d_path")
        if not pretrain_g or not pretrain_d:
            try:
                from rvc.lib.tools.pretrained_selector import pretrained_selector

                pretrain_g, pretrain_d = pretrained_selector(
                    str(cfg.get("vocoder", "HiFi-GAN")), int(cfg.get("sample_rate", 40000))
                )
            except Exception:
                # 선택 실패 시 빈 문자열로 진행
                pretrain_g, pretrain_d = "", ""
    else:
        pretrain_g = ""
        pretrain_d = ""

    # Epoch 고정: 항상 500으로 설정
    cfg["total_epoch"] = 500

    cmd = [
        sys.executable,
        str(train_script),
        str(cfg["model_name"]),
        str(cfg.get("save_every_epoch", 500)),
        str(cfg.get("total_epoch", 500)),
        str(pretrain_g),
        str(pretrain_d),
        str(cfg.get("gpu_ids", "0")),
        str(cfg.get("batch_size", 6)),
        str(cfg.get("sample_rate", 40000)),
        bool_as_str(cfg.get("save_only_latest", True)),
        bool_as_str(cfg.get("save_every_weights", False)),
        bool_as_str(cfg.get("cache_data_in_gpu", False)),
        bool_as_str(cfg.get("overtraining_detector", True)),
        str(cfg.get("overtraining_threshold", 50)),
        bool_as_str(cfg.get("cleanup", True)),
        str(cfg.get("vocoder", "HiFi-GAN")),
        bool_as_str(cfg.get("checkpointing", False)),
    ]
    print("[INFO] 학습 실행:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(project_root))


def rename_artifacts_to_uid(uid: str, logs_dir: Path):
    # 최신 G_*.pth를 uid.pth로 복사, 인덱스는 uid.index로 이미 생성됨
    exp_dir = logs_dir / uid
    pths = sorted((exp_dir).glob("G_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pths:
        target = exp_dir / f"{uid}.pth"
        if not target.exists():
            # 파일 복사 (원본 유지)
            import shutil

            shutil.copy2(pths[0], target)
            print(f"[INFO] 최종 체크포인트를 {target.name} 으로 저장했습니다.")


def run_index(cfg: dict, project_root: Path, logs_dir: Path):
    # 학습 후 인덱스 생성 (옵션)
    if cfg.get("skip_index", False):
        print("[INFO] 인덱스 생성을 스킵합니다.")
        return

    index_script = project_root / "rvc" / "train" / "process" / "extract_index.py"
    exp_dir = logs_dir / cfg["model_name"]
    cmd = [
        sys.executable,
        str(index_script),
        str(exp_dir),
        str(cfg.get("index_algorithm", "Auto")),
    ]
    print("[INFO] 인덱스 생성 실행:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(project_root))


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Runpod 학습 엔트리")
    parser.add_argument("--config", required=True, help="설정 파일 경로 (YAML)")
    # 자주 쓰는 옵션은 덮어쓰기 인자로도 제공
    parser.add_argument("--model_name")
    parser.add_argument("--dataset_path")
    parser.add_argument("--sample_rate", type=int)
    parser.add_argument("--gpu_ids")
    parser.add_argument("--skip_index", type=lambda x: x.lower() == "true")
    # S3/UID 옵션
    parser.add_argument("--uid")
    parser.add_argument("--s3_download", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--s3_upload", type=lambda x: x.lower() == "true", default=None)
    parser.add_argument("--delete_after_upload", type=lambda x: x.lower() == "true", default=None)
    return parser


def merge_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    # CLI 인자를 설정값 위에 덮어쓰기
    overrides = {
        "model_name": args.model_name,
        "dataset_path": args.dataset_path,
        "sample_rate": args.sample_rate,
        "gpu_ids": args.gpu_ids,
        "skip_index": args.skip_index,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def main():
    # 프로젝트 루트 설정
    project_root = add_project_root_to_syspath()

    # 설정 병합
    args = build_arg_parser().parse_args()
    cfg = load_config(args.config)
    cfg = merge_overrides(cfg, args)

    # 필수 키 검증
    required_keys = ["model_name", "dataset_path", "sample_rate"]
    for k in required_keys:
        if k not in cfg or cfg[k] in (None, ""):
            raise ValueError(f"설정값 '{k}'가 필요합니다.")

    # 샘플레이트 강제: 모든 학습을 48000 Hz로 고정
    cfg["sample_rate"] = 48000

    # 경로 해결 (Runpod/Colab 우선 경로 지원)
    logs_dir = resolve_logs_dir(project_root)
    dataset_path = resolve_dataset_path(cfg, project_root)

    # UID/S3 처리: uid가 주어지면 S3에서 내려받고 모델명 기본값을 uid로 설정
    uid = getattr(args, "uid", None)
    s3_download = getattr(args, "s3_download", None)
    s3_upload = getattr(args, "s3_upload", None)
    delete_after_upload = getattr(args, "delete_after_upload", None)

    if uid:
        # model_name이 지정되지 않았다면 uid로 설정
        cfg["model_name"] = cfg.get("model_name") or uid

        # s3_download 기본값: True
        if s3_download is None:
            s3_download = True
        # s3_upload 기본값: True (산출물 업로드)
        if s3_upload is None:
            s3_upload = True
        # 삭제 기본값: True (디스크 절약)
        if delete_after_upload is None:
            delete_after_upload = True

        if s3_download:
            base_dir = resolve_dataset_base_dir(project_root)
            uid_dir = base_dir / uid
            uid_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] S3에서 UID 데이터셋 다운로드: uid={uid}")
            download_uid_dataset(uid, uid_dir)
            dataset_path = str(uid_dir)
            cfg["dataset_path"] = dataset_path

    # 디렉토리 준비
    (logs_dir / cfg["model_name"]).mkdir(parents=True, exist_ok=True)

    # 파이프라인 실행
    run_preprocess(cfg, project_root, logs_dir, dataset_path)
    run_extract(cfg, project_root, logs_dir)
    run_train(cfg, project_root)
    run_index(cfg, project_root, logs_dir)

    # 산출물 이름 통일 및 업로드
    final_uid = cfg["model_name"]
    rename_artifacts_to_uid(final_uid, logs_dir)
    if uid and (s3_upload is True):
        print("[INFO] S3에 산출물 업로드 진행")
        from pathlib import Path as _P

        upload_artifacts(final_uid, logs_dir / final_uid)

    # 업로드 이후 로컬 정리
    try:
        if uid and (delete_after_upload is True):
            import shutil

            # 실험 로그 삭제
            exp_dir = logs_dir / final_uid
            if exp_dir.exists():
                shutil.rmtree(exp_dir, ignore_errors=True)
                print(f"[INFO] 실험 디렉토리 삭제: {exp_dir}")

            # UID 데이터셋 삭제 (S3에서 내려받은 경로인 경우만)
            base_dir = resolve_dataset_base_dir(project_root)
            uid_dir = base_dir / uid
            if os.path.abspath(cfg.get("dataset_path", "")).startswith(os.path.abspath(str(base_dir))):
                if uid_dir.exists():
                    shutil.rmtree(uid_dir, ignore_errors=True)
                    print(f"[INFO] UID 데이터셋 삭제: {uid_dir}")
    except Exception as cleanup_err:
        print(f"[WARN] 로컬 정리 중 오류: {cleanup_err}")


if __name__ == "__main__":
    main()


