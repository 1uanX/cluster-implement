from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


SCENE_DURATION_S = 0.1
RF_RANGE_MHZ = (0.0, 20000.0)
PW_RANGE_US = (0.05, 40.0)
AOA_RANGE_DEG = (-180.0, 180.0)


@dataclass(frozen=True)
class EmitterTemplate:
    template_id: int
    name: str
    base_rf_mhz: float
    rf_agility: str
    base_pw_us: float
    pw_agility: str
    base_prf_hz: float
    pri_agility: str
    base_aoa_deg: float
    scan_type: str


@dataclass
class SceneData:
    scene_id: str
    toa_s: np.ndarray
    rf_mhz: np.ndarray
    pw_us: np.ndarray
    aoa_deg: np.ndarray
    labels: np.ndarray
    far_hz: int
    feature_mode_hint: str
    template_ids: list[int]
    metadata: dict[str, Any]

    def to_metadata(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "far_hz": self.far_hz,
            "feature_mode_hint": self.feature_mode_hint,
            "template_ids": self.template_ids,
            "metadata": self.metadata,
            "pulse_count": int(self.labels.size),
            "emitter_count": int(len({label for label in self.labels.tolist() if label >= 0})),
            "fa_count": int(np.sum(self.labels < 0)),
        }


def rng_from_seed(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def build_emitter_library(seed: int = 20260421, size: int = 80) -> list[EmitterTemplate]:
    rng = rng_from_seed(seed)
    rf_agilities = ["fixed", "narrow", "switch", "wide"]
    pw_agilities = ["fixed", "narrow", "switch"]
    pri_agilities = ["fixed", "jitter", "stagger", "dwell"]
    scan_types = ["fixed", "sector", "rotating", "tracking"]
    library: list[EmitterTemplate] = []
    for template_id in range(size):
        library.append(
            EmitterTemplate(
                template_id=template_id,
                name=f"emitter_{template_id:03d}",
                base_rf_mhz=float(rng.uniform(500.0, 18500.0)),
                rf_agility=str(rng.choice(rf_agilities, p=[0.35, 0.25, 0.20, 0.20])),
                base_pw_us=float(rng.uniform(0.2, 20.0)),
                pw_agility=str(rng.choice(pw_agilities, p=[0.55, 0.25, 0.20])),
                base_prf_hz=float(rng.uniform(1000.0, 6000.0)),
                pri_agility=str(rng.choice(pri_agilities, p=[0.40, 0.25, 0.20, 0.15])),
                base_aoa_deg=float(rng.uniform(-170.0, 170.0)),
                scan_type=str(rng.choice(scan_types, p=[0.30, 0.25, 0.25, 0.20])),
            )
        )
    return library


def _generate_toa_sequence(template: EmitterTemplate, rng: np.random.Generator, duration_s: float) -> np.ndarray:
    pri_base_s = 1.0 / template.base_prf_hz
    times: list[float] = []
    current = float(rng.uniform(0.0, pri_base_s))
    stagger_pattern = np.asarray([0.82, 1.0, 1.18, 1.0], dtype=np.float64)
    dwell_pattern = np.asarray([0.85, 1.0, 1.15, 1.0], dtype=np.float64)
    pulse_index = 0
    while current < duration_s:
        times.append(current)
        if template.pri_agility == "fixed":
            pri_s = pri_base_s
        elif template.pri_agility == "jitter":
            pri_s = pri_base_s * max(0.6, 1.0 + rng.normal(0.0, 0.04))
        elif template.pri_agility == "stagger":
            pri_s = pri_base_s * stagger_pattern[pulse_index % stagger_pattern.size]
        else:
            pri_s = pri_base_s * dwell_pattern[(pulse_index // 8) % dwell_pattern.size]
        current += max(pri_s, pri_base_s * 0.25)
        pulse_index += 1
    return np.asarray(times, dtype=np.float64)


def _rf_profile(template: EmitterTemplate, count: int, rng: np.random.Generator) -> np.ndarray:
    base = template.base_rf_mhz
    if template.rf_agility == "fixed":
        values = np.full(count, base, dtype=np.float64)
    elif template.rf_agility == "narrow":
        values = base + rng.normal(0.0, 1.0, size=count)
    elif template.rf_agility == "switch":
        pattern = np.asarray([base - 8.0, base, base + 8.0, base], dtype=np.float64)
        values = np.take(pattern, np.arange(count) % pattern.size)
    else:
        pattern = np.asarray([base - 80.0, base - 25.0, base + 30.0, base + 85.0], dtype=np.float64)
        values = np.take(pattern, np.arange(count) % pattern.size) + rng.normal(0.0, 2.0, size=count)
    return values


def _pw_profile(template: EmitterTemplate, count: int, rng: np.random.Generator) -> np.ndarray:
    base = template.base_pw_us
    if template.pw_agility == "fixed":
        values = np.full(count, base, dtype=np.float64)
    elif template.pw_agility == "narrow":
        values = base + rng.normal(0.0, 0.08 * max(base, 0.3), size=count)
    else:
        pattern = np.asarray([0.85, 1.0, 1.2, 1.0], dtype=np.float64)
        values = base * np.take(pattern, np.arange(count) % pattern.size)
    return np.clip(values, PW_RANGE_US[0], PW_RANGE_US[1])


def _aoa_profile(template: EmitterTemplate, toa_s: np.ndarray) -> np.ndarray:
    base = template.base_aoa_deg
    if template.scan_type == "fixed":
        values = np.full_like(toa_s, base)
    elif template.scan_type == "sector":
        values = base + 2.0 * np.sin(2.0 * np.pi * toa_s / SCENE_DURATION_S)
    elif template.scan_type == "rotating":
        values = base + 4.0 * np.sin(4.0 * np.pi * toa_s / SCENE_DURATION_S)
    else:
        values = base + 0.7 * np.sin(6.0 * np.pi * toa_s / SCENE_DURATION_S)
    return np.clip(values, AOA_RANGE_DEG[0], AOA_RANGE_DEG[1])


def _apply_sensor_model(
    rf_mhz: np.ndarray,
    pw_us: np.ndarray,
    aoa_deg: np.ndarray,
    missing_rate: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keep_mask = rng.random(rf_mhz.size) >= missing_rate
    if not np.any(keep_mask):
        keep_mask[rng.integers(0, rf_mhz.size)] = True
    rf = rf_mhz[keep_mask] + rng.normal(0.0, 0.1, size=int(keep_mask.sum()))
    pw = pw_us[keep_mask] + rng.normal(0.0, 0.02, size=int(keep_mask.sum()))
    aoa = aoa_deg[keep_mask] + rng.normal(0.0, 1.0, size=int(keep_mask.sum()))
    return keep_mask, rf, np.clip(pw, PW_RANGE_US[0], PW_RANGE_US[1]), np.clip(aoa, *AOA_RANGE_DEG)


def generate_scene(
    scene_id: str,
    far_hz: int,
    seed: int,
    emitter_library: list[EmitterTemplate],
    max_emitters: int = 9,
    missing_rate: float = 0.03,
) -> SceneData:
    rng = rng_from_seed(seed)
    receiver_center_mhz = float(rng.uniform(0.0, 20000.0))
    receiver_bandwidth_mhz = 2500.0
    num_emitters = int(rng.integers(3, max_emitters + 1))
    inband_candidates = [
        template
        for template in emitter_library
        if abs(template.base_rf_mhz - receiver_center_mhz) <= receiver_bandwidth_mhz * 0.45
    ]
    if len(inband_candidates) < num_emitters:
        ordered = sorted(emitter_library, key=lambda template: abs(template.base_rf_mhz - receiver_center_mhz))
        candidate_pool = ordered
    else:
        candidate_pool = list(rng.permutation(inband_candidates))
    templates: list[EmitterTemplate] = []
    for template in candidate_pool:
        if len(templates) >= num_emitters:
            break
        if any(abs(template.base_aoa_deg - other.base_aoa_deg) < 18.0 for other in templates):
            continue
        templates.append(template)
    if len(templates) < num_emitters:
        for template in candidate_pool:
            if len(templates) >= num_emitters:
                break
            if template in templates:
                continue
            templates.append(template)

    toa_parts: list[np.ndarray] = []
    rf_parts: list[np.ndarray] = []
    pw_parts: list[np.ndarray] = []
    aoa_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []

    for label, template in enumerate(templates):
        toa_s = _generate_toa_sequence(template, rng, SCENE_DURATION_S)
        rf_mhz = _rf_profile(template, toa_s.size, rng)
        pw_us = _pw_profile(template, toa_s.size, rng)
        aoa_deg = _aoa_profile(template, toa_s)

        in_band = np.abs(rf_mhz - receiver_center_mhz) <= receiver_bandwidth_mhz / 2.0
        if not np.any(in_band):
            continue
        toa_s = toa_s[in_band]
        rf_mhz = rf_mhz[in_band]
        pw_us = pw_us[in_band]
        aoa_deg = aoa_deg[in_band]
        if toa_s.size == 0:
            continue

        keep_mask, rf_mhz, pw_us, aoa_deg = _apply_sensor_model(rf_mhz, pw_us, aoa_deg, missing_rate, rng)
        toa_s = toa_s[keep_mask]
        if toa_s.size == 0:
            continue
        toa_parts.append(toa_s)
        rf_parts.append(rf_mhz)
        pw_parts.append(pw_us)
        aoa_parts.append(aoa_deg)
        label_parts.append(np.full(toa_s.size, label, dtype=np.int32))

    fa_count = int(rng.poisson(far_hz * SCENE_DURATION_S))
    if fa_count > 0:
        toa_parts.append(np.sort(rng.uniform(0.0, SCENE_DURATION_S, size=fa_count)))
        rf_parts.append(rng.uniform(*RF_RANGE_MHZ, size=fa_count))
        pw_parts.append(rng.uniform(*PW_RANGE_US, size=fa_count))
        aoa_parts.append(rng.uniform(*AOA_RANGE_DEG, size=fa_count))
        label_parts.append(np.full(fa_count, -1, dtype=np.int32))

    toa_s = np.concatenate(toa_parts) if toa_parts else np.empty(0, dtype=np.float64)
    rf_mhz = np.concatenate(rf_parts) if rf_parts else np.empty(0, dtype=np.float64)
    pw_us = np.concatenate(pw_parts) if pw_parts else np.empty(0, dtype=np.float64)
    aoa_deg = np.concatenate(aoa_parts) if aoa_parts else np.empty(0, dtype=np.float64)
    labels = np.concatenate(label_parts) if label_parts else np.empty(0, dtype=np.int32)
    order = np.argsort(toa_s, kind="mergesort")
    metadata = {
        "receiver_center_mhz": receiver_center_mhz,
        "receiver_bandwidth_mhz": receiver_bandwidth_mhz,
        "missing_rate": missing_rate,
        "scene_duration_s": SCENE_DURATION_S,
    }
    return SceneData(
        scene_id=scene_id,
        toa_s=toa_s[order],
        rf_mhz=rf_mhz[order],
        pw_us=pw_us[order],
        aoa_deg=aoa_deg[order],
        labels=labels[order],
        far_hz=far_hz,
        feature_mode_hint="rf_pw,aoa_pw",
        template_ids=[template.template_id for template in templates],
        metadata=metadata,
    )


def save_scene_npz(scene: SceneData, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        toa_s=scene.toa_s,
        rf_mhz=scene.rf_mhz,
        pw_us=scene.pw_us,
        aoa_deg=scene.aoa_deg,
        labels=scene.labels,
        metadata_json=np.asarray(json.dumps(scene.to_metadata(), ensure_ascii=True)),
    )


def build_dataset_splits(
    output_root: Path,
    emitter_library: list[EmitterTemplate],
    seed: int = 20260421,
    train_count: int = 240,
    val_count: int = 60,
    test_count: int = 60,
) -> dict[str, Any]:
    rng = rng_from_seed(seed)
    splits = {"train": train_count, "val": val_count, "test": test_count}
    far_choices = [100, 1000, 10000, 50000]
    manifest: dict[str, Any] = {
        "dataset_name": "incremental_deinterleaving_repro_v1",
        "seed": seed,
        "splits": {},
    }
    for split_name, count in splits.items():
        records: list[dict[str, Any]] = []
        for index in range(count):
            far_hz = int(far_choices[index % len(far_choices)])
            scene = generate_scene(
                scene_id=f"{split_name}_{index:04d}",
                far_hz=far_hz,
                seed=int(rng.integers(1, 2**31 - 1)),
                emitter_library=emitter_library,
            )
            rel_path = Path(split_name) / f"{scene.scene_id}.npz"
            save_scene_npz(scene, output_root / rel_path)
            record = scene.to_metadata()
            record["npz_path"] = rel_path.as_posix()
            records.append(record)
        manifest["splits"][split_name] = {"count": count, "records": records}
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def save_emitter_library(library: list[EmitterTemplate], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps([asdict(item) for item in library], indent=2), encoding="utf-8")
