import os
from typing import Optional

from huggingface_hub import snapshot_download as hf_snapshot_download
from modelscope import snapshot_download as ms_snapshot_download


def _normalize_provider(provider: Optional[str]) -> str:
    value = (provider or os.getenv("MODEL_DOWNLOAD_PRIORITY", "modelscope")).strip().lower()
    if value in {"modelscope", "ms"}:
        return "modelscope"
    if value in {"huggingface", "hf"}:
        return "huggingface"
    raise ValueError(f"Unsupported download provider: {value}. Use 'modelscope' or 'huggingface'.")


def _is_model_ready(local_path: str) -> bool:
    return os.path.isdir(local_path) and len(os.listdir(local_path)) > 0


def _download_with_modelscope(model_id: str, local_dir: str, local_dir_use_symlinks: Optional[bool]) -> None:
    kwargs = {"local_dir": local_dir}
    if local_dir_use_symlinks is not None:
        kwargs["local_dir_use_symlinks"] = local_dir_use_symlinks
    ms_snapshot_download(model_id, **kwargs)


def _download_with_huggingface(model_id: str, local_dir: str, local_dir_use_symlinks: Optional[bool]) -> None:
    kwargs = {"repo_id": model_id, "local_dir": local_dir}
    if local_dir_use_symlinks is not None:
        kwargs["local_dir_use_symlinks"] = local_dir_use_symlinks
    hf_snapshot_download(**kwargs)


def ensure_model_downloaded(
    model_name_or_path: str,
    local_dir: Optional[str] = None,
    local_dir_use_symlinks: Optional[bool] = None,
    force_download: bool = False,
    download_priority: Optional[str] = None,
) -> str:
    target_dir = local_dir or os.path.join("./model", model_name_or_path)

    if not force_download and _is_model_ready(target_dir):
        print(f"✅ 使用本地模型: {target_dir}")
        return target_dir

    primary = _normalize_provider(download_priority)
    providers = [primary, "huggingface" if primary == "modelscope" else "modelscope"]
    errors = []

    for provider in providers:
        try:
            print(f"⬇️ 使用 {provider} 下载模型: {model_name_or_path} -> {target_dir}")
            if provider == "modelscope":
                _download_with_modelscope(model_name_or_path, target_dir, local_dir_use_symlinks)
            else:
                _download_with_huggingface(model_name_or_path, target_dir, local_dir_use_symlinks)
            print(f"✅ 模型下载完成: {target_dir}")
            return target_dir
        except Exception as exc:
            errors.append(f"{provider}: {exc}")
            print(f"⚠️ {provider} 下载失败，尝试下一个下载源。")

    raise RuntimeError(f"All download providers failed for '{model_name_or_path}'. Details: {' | '.join(errors)}")
