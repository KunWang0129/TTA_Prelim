from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelBlock:
    family: str
    size: str
    checkpoint_dir: Optional[str] = None


@dataclass
class DataBlock:
    dataset: str
    split: str = "train"
    max_examples: Optional[int] = None
    shuffle_seed: Optional[int] = None
    system_prompt: Optional[str] = None


@dataclass
class AdaptationBlock:
    target_layers: Optional[List[int]] = None
    batch_size: int = 1
    num_examples: Optional[int] = None
    device: Optional[str] = None
    c1: float = 0.015
    c2: float = 0.0


@dataclass
class OutputBlock:
    cache_root: str = "cache"
    run_tag: Optional[str] = None
    save_fp16: bool = False


@dataclass
class InferenceAdaptedBlock:
    name: str = "google_baseline"
    run_tag: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    cache_root: str = "cache"

    @property
    def identifier(self) -> str:
        return self.run_tag or self.name


@dataclass
class InferenceGenerationBlock:
    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: Optional[int] = None
    do_sample: bool = False


@dataclass
class InferenceRuntimeBlock:
    device: Optional[str] = None


@dataclass
class InferenceOutputBlock:
    root: str = "output"
    filename_suffix: str = "predictions"
    save_config: bool = True


@dataclass
class GoogleBaselineConfig:
    path: Path
    model: ModelBlock
    data: DataBlock
    adaptation: AdaptationBlock
    output: OutputBlock

    @property
    def full_model_name(self) -> str:
        return f"{self.model.family}-{self.model.size}"

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["path"] = str(self.path)
        return raw


@dataclass
class InferenceConfig:
    path: Path
    model: ModelBlock
    adapted: InferenceAdaptedBlock
    data: DataBlock
    generation: InferenceGenerationBlock
    runtime: InferenceRuntimeBlock
    output: InferenceOutputBlock

    @property
    def full_model_name(self) -> str:
        return f"{self.model.family}-{self.model.size}"

    @property
    def adaptation_label(self) -> str:
        return self.adapted.identifier

    def default_adapted_dir(self) -> Path:
        base = Path(self.adapted.cache_root) / self.data.dataset / self.full_model_name
        return base / self.adapted.identifier

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["path"] = str(self.path)
        return payload


def _normalize_layers(value: Any) -> Optional[List[int]]:
    if value is None:
        return None
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    raise TypeError("target_layers must be an int, a sequence of ints, or null")


def load_google_baseline_config(config_path: str | Path) -> GoogleBaselineConfig:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file '{path}' does not exist.")

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    model_payload: Dict[str, Any] = payload.get("model") or {}
    data_payload: Dict[str, Any] = payload.get("data") or {}
    adaptation_payload: Dict[str, Any] = payload.get("adaptation") or {}
    output_payload: Dict[str, Any] = payload.get("output") or {}

    if "family" not in model_payload or "size" not in model_payload:
        raise ValueError("Config must define model.family and model.size")

    model_block = ModelBlock(
        family=str(model_payload["family"]),
        size=str(model_payload["size"]),
        checkpoint_dir=model_payload.get("checkpoint_dir"),
    )

    data_block = DataBlock(
        dataset=str(data_payload.get("dataset", "sum")),
        split=str(data_payload.get("split", "train")),
        max_examples=data_payload.get("max_examples"),
        shuffle_seed=data_payload.get("shuffle_seed"),
        system_prompt=data_payload.get("system_prompt"),
    )

    device_override = adaptation_payload.get("device")
    if isinstance(device_override, str) and device_override.lower() == "auto":
        device_override = None

    adaptation_block = AdaptationBlock(
        target_layers=_normalize_layers(adaptation_payload.get("target_layers")),
        batch_size=int(adaptation_payload.get("batch_size", 1)),
        num_examples=adaptation_payload.get("num_examples"),
        device=device_override,
        c1=float(adaptation_payload.get("c1", 0.015)),
        c2=float(adaptation_payload.get("c2", 0.0)),
    )

    output_block = OutputBlock(
        cache_root=str(output_payload.get("cache_root", "cache")),
        run_tag=output_payload.get("run_tag"),
        save_fp16=bool(output_payload.get("save_fp16", False)),
    )

    return GoogleBaselineConfig(
        path=path,
        model=model_block,
        data=data_block,
        adaptation=adaptation_block,
        output=output_block,
    )


def load_inference_config(config_path: str | Path) -> InferenceConfig:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file '{path}' does not exist.")

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    model_payload: Dict[str, Any] = payload.get("model") or {}
    adapted_payload: Dict[str, Any] = payload.get("adapted") or {}
    data_payload: Dict[str, Any] = payload.get("data") or {}
    generation_payload: Dict[str, Any] = payload.get("generation") or {}
    runtime_payload: Dict[str, Any] = payload.get("runtime") or {}
    output_payload: Dict[str, Any] = payload.get("output") or {}

    if "family" not in model_payload or "size" not in model_payload:
        raise ValueError("Config must define model.family and model.size")

    model_block = ModelBlock(
        family=str(model_payload["family"]),
        size=str(model_payload["size"]),
        checkpoint_dir=model_payload.get("checkpoint_dir"),
    )

    adapted_block = InferenceAdaptedBlock(
        name=str(adapted_payload.get("name", "google_baseline")),
        run_tag=adapted_payload.get("run_tag"),
        checkpoint_dir=adapted_payload.get("checkpoint_dir"),
        cache_root=str(adapted_payload.get("cache_root", "cache")),
    )

    data_block = DataBlock(
        dataset=str(data_payload.get("dataset", "sum")),
        split=str(data_payload.get("split", "validation")),
        max_examples=data_payload.get("max_examples"),
        shuffle_seed=data_payload.get("shuffle_seed"),
        system_prompt=data_payload.get("system_prompt"),
    )

    top_k_value = generation_payload.get("top_k")
    if top_k_value is not None:
        top_k_value = int(top_k_value)

    generation_block = InferenceGenerationBlock(
        max_new_tokens=int(generation_payload.get("max_new_tokens", 64)),
        temperature=float(generation_payload.get("temperature", 0.0)),
        top_p=float(generation_payload.get("top_p", 1.0)),
        top_k=top_k_value,
        do_sample=bool(generation_payload.get("do_sample", False)),
    )

    device_override = runtime_payload.get("device")
    if isinstance(device_override, str) and device_override.lower() == "auto":
        device_override = None

    runtime_block = InferenceRuntimeBlock(
        device=device_override,
    )

    output_block = InferenceOutputBlock(
        root=str(output_payload.get("root", "output")),
        filename_suffix=str(output_payload.get("filename_suffix", "predictions")),
        save_config=bool(output_payload.get("save_config", True)),
    )

    return InferenceConfig(
        path=path,
        model=model_block,
        adapted=adapted_block,
        data=data_block,
        generation=generation_block,
        runtime=runtime_block,
        output=output_block,
    )


__all__ = [
    "GoogleBaselineConfig",
    "ModelBlock",
    "DataBlock",
    "AdaptationBlock",
    "OutputBlock",
    "load_google_baseline_config",
    "InferenceConfig",
    "InferenceAdaptedBlock",
    "InferenceGenerationBlock",
    "InferenceRuntimeBlock",
    "InferenceOutputBlock",
    "load_inference_config",
]
