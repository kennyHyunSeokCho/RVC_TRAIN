import argparse
import os
import sys
import subprocess
import json
from pathlib import Path

import yaml
import librosa
import soundfile as sf
import numpy as np
import shutil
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


def _collect_audio_files(root_dir: Path):
    audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    candidates = []
    for p in root_dir.iterdir():
        if p.is_file() and p.suffix.lower() in audio_exts:
            candidates.append(p)
    uploads = root_dir / "uploads"
    if uploads.exists() and uploads.is_dir():
        for p in uploads.rglob("*"):
            if p.is_file() and p.suffix.lower() in audio_exts:
                candidates.append(p)
    return candidates


def ensure_numeric_sid_structure(root_dir: Path, sample_rate: int) -> Path:
    """
    전처리기는 입력 루트 하위에 숫자 폴더(SID) 구조를 기대한다.
    예) <dataset_root>/0/*.wav
    이 함수를 통해 루트에 오디오가 바로 있으면 0/ 아래로 이동시킨다.
    """
    # 이미 숫자 폴더가 있으면 그대로 사용
    numeric_dirs = [p for p in root_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    if numeric_dirs:
        return root_dir
    # 그렇지 않다면 0 폴더로 정규화
    target = root_dir / "0"
    target.mkdir(parents=True, exist_ok=True)
    # 원본 후보 수집 후 ffmpeg로 재인코딩(비유한/비유효 샘플 정리)
    sources = _collect_audio_files(root_dir)
    for idx, src in enumerate(sorted(sources)):
        out = target / f"{idx:04d}.wav"
        try:
            # ffmpeg로 48kHz, mono, PCM 16비트 재인코딩
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            # ffmpeg 실패 시 파이썬 경로로 재인코딩
            try:
                y, sr = librosa.load(str(src), sr=sample_rate, mono=True)
                # NaN/Inf 제거
                if not np.isfinite(y).all():
                    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
                sf.write(str(out), y, sample_rate, subtype="PCM_16")
            except Exception:
                continue

    # 원본 uploads 폴더는 제거하여 전처리가 원천 파일을 다시 집지 않도록 함
    uploads = root_dir / "uploads"
    if uploads.exists() and uploads.is_dir():
        shutil.rmtree(uploads, ignore_errors=True)

    # 루트에 남아있는 원본 오디오 파일도 제거(이관 후)
    for p in list(root_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
    return root_dir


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
    # normalization_mode 안전 모드: 'post'는 무음 구간에서 NaN을 유발할 수 있으므로 'pre'로 강제
    normalization_mode = cfg.get("normalization_mode", "post")
    if normalization_mode == "post":
        normalization_mode = "pre"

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
        str(normalization_mode),
    ]
    print("[INFO] 전처리 실행:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(project_root))
    # 전처리 산출물 개수 점검
    slices = list((exp_dir / "sliced_audios").glob("*.wav"))
    if len(slices) < 3:
        print(f"[WARN] 전처리 산출물이 적습니다. sliced_audios={len(slices)}. chunk_len을 줄이거나 원본 오디오를 점검하세요.")


def run_extract(cfg: dict, project_root: Path, logs_dir: Path):
    # F0/임베딩 추출 (이미 완료된 경우 스킵 옵션)
    exp_dir = logs_dir / cfg["model_name"]
    extracted = exp_dir / "extracted"
    f0_dir = exp_dir / "f0"
    f0v_dir = exp_dir / "f0_voiced"

    # RMVPE 등 predictor 모델 선행 다운로드(없을 때)
    try:
        rmvpe_path = project_root / "rvc" / "models" / "predictors" / "rmvpe.pt"
        if not rmvpe_path.exists():
            from rvc.lib.tools.prerequisites_download import prequisites_download_pipeline

            print("[INFO] predictor 모델 다운로드 시작 (rmvpe 등)…")
            prequisites_download_pipeline(
                pretraineds_hifigan=False, models=True, exe=False
            )
    except Exception as e:
        print(f"[WARN] predictor 사전 다운로드 실패: {e}. 진행은 계속합니다.")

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

    # 데이터 수에 따라 batch_size 자동 조정(최소 3배치 확보)
    try:
        exp_dir = project_root / "logs" / cfg["model_name"]
        sliced = list((exp_dir / "sliced_audios").glob("*.wav"))
        num_items = len(sliced)
        if num_items > 0:
            target_batches = 3
            auto_bs = max(1, num_items // target_batches)
            if cfg.get("batch_size", 6) > auto_bs:
                print(f"[INFO] 데이터 수가 적어 batch_size를 {cfg.get('batch_size',6)}→{auto_bs}로 자동 조정합니다. (items={num_items})")
                cfg["batch_size"] = auto_bs
    except Exception:
        pass

    # best epoch 저장 비활성화 (디스크 절약)
    os.environ["SAVE_BEST_EPOCH"] = "0"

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
    # 최신 G_*.pth를 uid.pth로 이동, 인덱스는 uid.index로 이미 생성됨
    exp_dir = logs_dir / uid
    pths = sorted((exp_dir).glob("G_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pths:
        target = exp_dir / f"{uid}.pth"
        if not target.exists():
            os.replace(pths[0], target)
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
        # 모델명은 항상 uid로 강제 (산출물 이름 통일)
        cfg["model_name"] = uid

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
            try:
                download_uid_dataset(uid, uid_dir)
                ensure_numeric_sid_structure(uid_dir, cfg["sample_rate"])
                dataset_path = str(uid_dir)
                cfg["dataset_path"] = dataset_path
            except FileNotFoundError as notfound:
                print(f"[WARN] {notfound}")
                if cfg.get("dataset_path") and os.path.isdir(cfg["dataset_path"]):
                    print("[INFO] 로컬 dataset_path로 대체하여 진행합니다:", cfg["dataset_path"]) 
                else:
                    raise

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


