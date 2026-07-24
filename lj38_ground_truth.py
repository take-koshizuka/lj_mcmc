#!/usr/bin/env python3
"""Reference LJ-38 samples from population annealing in a smooth container."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


# ============================================================================
# CONFIG -- PAPER_SCALE is the only intended user-facing switch.
# ============================================================================

PAPER_SCALE = False

N_ATOMS = 38
DIMENSION = 3
R_WALL = 2.75
K_WALL = 100.0
BETA_START = 1.0
BETA_END = 20.0
ESS_TARGET_FRACTION = 0.95
RESAMPLING_ESS_FRACTION = 0.50
OUTPUT_DIRECTORY = "./lj38_ground_truth"
BASE_SEED = 380038

PILOT_POPULATION = 512
PILOT_INDEPENDENT_RUNS = 8
PILOT_HIGH_T_BURNIN_STEPS = 1500
PILOT_MALA_STEPS_PER_TEMPERATURE = 400
PILOT_TUNING_STEPS = 50
PILOT_CLASSIFY_SAMPLES_PER_SNAPSHOT = 256
PILOT_FINAL_EQUILIBRATION_STEPS = 2000
PILOT_FINAL_NUMBER_OF_DRAWS = 2
PILOT_FINAL_THINNING_STEPS = 500

PAPER_POPULATION = 16000
PAPER_INDEPENDENT_RUNS = 10
PAPER_HIGH_T_BURNIN_STEPS = 20000
PAPER_MALA_STEPS_PER_TEMPERATURE = 20000
PAPER_TUNING_STEPS = 100
PAPER_CLASSIFY_SAMPLES_PER_SNAPSHOT = 1024
PAPER_FINAL_EQUILIBRATION_STEPS = 20000
PAPER_FINAL_NUMBER_OF_DRAWS = 5
PAPER_FINAL_THINNING_STEPS = 5000

MALA_CHUNK_SIZE = 1024
FIRE_CHUNK_SIZE = 256
AUXILIARY_TUNER_POPULATION = 128
TUNER_SUBSET_SIZE = 64
INITIAL_MALA_STEP_SIZE = 0.01
MALA_MIN_STEP_SIZE = 1.0e-5
MALA_MAX_STEP_SIZE = 0.25
MALA_TARGET_ACCEPTANCE = 0.50
MALA_GRADIENT_NORM_CLIP = 1000.0
ACCEPTANCE_LOW = 0.30
ACCEPTANCE_HIGH = 0.70

SNAPSHOT_T_MIN = 0.10
SNAPSHOT_T_MAX = 0.23
SNAPSHOT_MIN_BETA_SPACING = 0.25
NEIGHBOR_CUTOFF = 1.5
SELECTION_EPSILON = 1.0e-12

FIRE_FORCE_TOLERANCE = 1.0e-5
FIRE_MAX_ITERATIONS = 10000
FIRE_SEED_MAX_ITERATIONS = 30000
FIRE_DT_INITIAL = 0.002
FIRE_DT_MAXIMUM = 0.05
FIRE_DT_MINIMUM = 1.0e-8
FIRE_ALPHA_INITIAL = 0.10
FIRE_N_MIN = 5
FIRE_F_INC = 1.10
FIRE_F_DEC = 0.50
FIRE_F_ALPHA = 0.99
FIRE_MAX_ATOM_DISPLACEMENT = 0.05
FIRE_COLLISION_DISTANCE = 0.20
FIRE_RETRY_MAX_ITERATIONS = 20000
FIRE_RETRY_DT_INITIAL = 0.0005
FIRE_RETRY_DT_MAXIMUM = 0.02
FIRE_RETRY_MAX_ATOM_DISPLACEMENT = 0.015

FCC_SCALE_TRIALS = (0.96, 0.98, 1.00, 1.02, 1.04)
ICO_RANDOM_CANDIDATES_PILOT = 24
ICO_RANDOM_CANDIDATES_PAPER = 96
ICO_FINGERPRINT_MIN_DISTANCE = 1.0e-3
LIQUID_MIN_INITIAL_DISTANCE = 0.72
LIQUID_INITIAL_RADIUS = 2.20
LIQUID_RELAXATION_STEPS = 300
LIQUID_BASE_POOL_SIZE = 32
INITIAL_NOISE_STD = 0.025

QUENCH_FAILURE_MAX = 0.01
BASIN_STANDARD_ERROR_MAX = 0.05
FINAL_REWEIGHT_ESS_MIN_FRACTION = 0.80
SOLID_WALL_NEGLIGIBLE_MAX = 1.0e-8
SOLID_WALL_NEGLIGIBLE_FRACTION = 0.99
MIN_ANCESTRY_FRACTION = 0.01
ENERGY_INVARIANCE_RTOL = 1.0e-10
ENERGY_INVARIANCE_ATOL = 1.0e-10
FINITE_DIFFERENCE_STEP = 1.0e-6
FINITE_DIFFERENCE_RELATIVE_TOLERANCE = 2.0e-5

CHECKPOINT_FORMAT_VERSION = 2
CLASSIFIER_FORMAT_VERSION = 2
TARGET_SPEC_FORMAT_VERSION = 2
PIPELINE_FORMAT_VERSION = 2
REQUIRED_DIAGNOSTIC_PNGS = (
    "basin_fractions_vs_temperature.png",
    "fcc_ico_free_energy_gap.png",
    "pca_scatter_by_basin.png",
    "selected_temperature_energy_histograms.png",
    "mala_acceptance_and_step_size.png",
    "genealogical_diversity.png",
    "wall_energy_diagnostics.png",
)


def _load_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError:
        print(
            "PyTorch is required and is not installed. In Google Colab, use a "
            "standard runtime, which includes PyTorch. In this project, run "
            "`uv sync --python 3.11` and then "
            "`uv run --no-sync python lj38_ground_truth.py`. For other "
            "CUDA/ROCm variants, install the matching build from "
            "https://pytorch.org/get-started/locally/ and rerun.",
            file=sys.stderr,
        )
        raise SystemExit(2)


torch = _load_torch()


def _ensure_lightweight_dependencies() -> None:
    packages = (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("joblib", "joblib"),
        ("tqdm", "tqdm"),
        ("ase", "ase"),
    )
    for import_name, package_name in packages:
        try:
            importlib.import_module(import_name)
        except ImportError:
            print(f"Installing missing dependency: {package_name}")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", package_name]
            )
            importlib.invalidate_caches()


_ensure_lightweight_dependencies()

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.cluster import Icosahedron, Octahedron
from scipy import special
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


Tensor = torch.Tensor
PathLike = str | os.PathLike[str]
PAIR_INDICES = torch.triu_indices(N_ATOMS, N_ATOMS, offset=1, device="cpu")
PAIR_I = PAIR_INDICES[0]
PAIR_J = PAIR_INDICES[1]
assert int(PAIR_I.numel()) == 703
_PAIR_DEVICE_CACHE: dict[str, tuple[Tensor, Tensor]] = {
    "cpu": (PAIR_I, PAIR_J)
}

FCC = 0
ICOSAHEDRAL = 1
LIQUID = 2
UNCLASSIFIED = -1
FAMILY_NAMES = {FCC: "FCC", ICOSAHEDRAL: "ICOSAHEDRAL", LIQUID: "LIQUID"}


@dataclass(frozen=True)
class Config:
    population: int
    independent_runs: int
    high_t_burnin_steps: int
    mala_steps_per_temperature: int
    tuning_steps: int
    classify_samples_per_snapshot: int
    final_equilibration_steps: int
    final_number_of_draws: int
    final_thinning_steps: int
    paper_scale: bool
    output_dir: str = OUTPUT_DIRECTORY
    n_atoms: int = N_ATOMS
    beta_start: float = BETA_START
    beta_end: float = BETA_END
    ess_target_fraction: float = ESS_TARGET_FRACTION
    seed: int = BASE_SEED


@dataclass
class FireResult:
    coordinates: Tensor
    energies: Tensor
    max_forces: Tensor
    converged: Tensor
    collision_detected: Tensor
    nonfinite_detected: Tensor
    iterations: Tensor
    retry_attempted: Tensor


@dataclass
class MALAResult:
    coordinates: Tensor
    energies: Tensor
    acceptance_rate: float


@dataclass
class RunState:
    coordinates: Tensor
    energies: Tensor
    ancestry_ids: Tensor
    seed_family_ids: Tensor
    log_particle_weights: Tensor
    log_normalization_ratio: float
    rng: np.random.Generator
    torch_generator: torch.Generator
    last_acceptance: float = math.nan
    last_ess: float = math.nan


def make_config() -> Config:
    if PAPER_SCALE:
        return Config(
            population=PAPER_POPULATION,
            independent_runs=PAPER_INDEPENDENT_RUNS,
            high_t_burnin_steps=PAPER_HIGH_T_BURNIN_STEPS,
            mala_steps_per_temperature=PAPER_MALA_STEPS_PER_TEMPERATURE,
            tuning_steps=PAPER_TUNING_STEPS,
            classify_samples_per_snapshot=PAPER_CLASSIFY_SAMPLES_PER_SNAPSHOT,
            final_equilibration_steps=PAPER_FINAL_EQUILIBRATION_STEPS,
            final_number_of_draws=PAPER_FINAL_NUMBER_OF_DRAWS,
            final_thinning_steps=PAPER_FINAL_THINNING_STEPS,
            paper_scale=True,
        )
    return Config(
        population=PILOT_POPULATION,
        independent_runs=PILOT_INDEPENDENT_RUNS,
        high_t_burnin_steps=PILOT_HIGH_T_BURNIN_STEPS,
        mala_steps_per_temperature=PILOT_MALA_STEPS_PER_TEMPERATURE,
        tuning_steps=PILOT_TUNING_STEPS,
        classify_samples_per_snapshot=PILOT_CLASSIFY_SAMPLES_PER_SNAPSHOT,
        final_equilibration_steps=PILOT_FINAL_EQUILIBRATION_STEPS,
        final_number_of_draws=PILOT_FINAL_NUMBER_OF_DRAWS,
        final_thinning_steps=PILOT_FINAL_THINNING_STEPS,
        paper_scale=False,
    )


def _validate_positions(x: Tensor) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 3 or tuple(x.shape[1:]) != (N_ATOMS, DIMENSION):
        raise ValueError(f"x must have shape [batch, {N_ATOMS}, {DIMENSION}]")
    if not x.dtype.is_floating_point:
        raise TypeError("x must have a floating-point dtype")


def project_zcom(x: Tensor) -> Tensor:
    """Project batched positions onto the zero-center-of-mass subspace."""
    _validate_positions(x)
    return x - x.mean(dim=1, keepdim=True)


def _as_float64_centered(x: Tensor) -> Tensor:
    return project_zcom(x.to(dtype=torch.float64))


def _pair_displacements(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    pair_i, pair_j = _pair_indices_for_device(x.device)
    d = x[:, pair_i, :] - x[:, pair_j, :]
    squared = torch.sum(d * d, dim=-1)
    valid = torch.isfinite(squared) & (squared > 0.0)
    safe_squared = torch.where(valid, squared, torch.ones_like(squared))
    return d, safe_squared, valid


def _pair_indices_for_device(device: torch.device) -> tuple[Tensor, Tensor]:
    key = str(device)
    cached = _PAIR_DEVICE_CACHE.get(key)
    if cached is None:
        cached = (
            PAIR_I.to(device=device, non_blocking=True),
            PAIR_J.to(device=device, non_blocking=True),
        )
        _PAIR_DEVICE_CACHE[key] = cached
    return cached


def lj_bare_energy_and_grad(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return uncut bare LJ energies and analytic gradients."""
    centered = _as_float64_centered(x)
    displacement, squared, valid_pairs = _pair_displacements(centered)
    inv_r2 = squared.reciprocal()
    inv_r6 = inv_r2 * inv_r2 * inv_r2
    pair_energy = 4.0 * (inv_r6 * inv_r6 - inv_r6)
    energies = pair_energy.sum(dim=1)
    coefficient = 24.0 * (inv_r2**4 - 2.0 * inv_r2**7)
    pair_gradient = coefficient.unsqueeze(-1) * displacement
    gradient = torch.zeros_like(centered)
    pair_i, pair_j = _pair_indices_for_device(centered.device)
    scatter_i = pair_i.view(1, -1, 1).expand(centered.shape[0], -1, 3)
    scatter_j = pair_j.view(1, -1, 1).expand(centered.shape[0], -1, 3)
    gradient.scatter_add_(1, scatter_i, pair_gradient)
    gradient.scatter_add_(1, scatter_j, -pair_gradient)
    gradient = gradient - gradient.mean(dim=1, keepdim=True)
    sample_valid = valid_pairs.all(dim=1)
    sample_valid &= torch.isfinite(energies)
    sample_valid &= torch.isfinite(gradient).all(dim=(1, 2))
    energies = torch.where(
        sample_valid, energies, torch.full_like(energies, torch.inf)
    )
    gradient = torch.where(
        sample_valid[:, None, None],
        gradient,
        torch.full_like(gradient, torch.nan),
    )
    return energies, gradient


def wall_energy_and_grad(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return smooth flat-bottom wall energies and projected gradients."""
    centered = _as_float64_centered(x)
    radius = torch.linalg.vector_norm(centered, dim=-1)
    excess = torch.relu(radius - R_WALL)
    energies = K_WALL * torch.sum(excess**4, dim=1)
    safe_radius = torch.where(radius > 0.0, radius, torch.ones_like(radius))
    raw_gradient = (
        4.0
        * K_WALL
        * excess.pow(3).unsqueeze(-1)
        * centered
        / safe_radius.unsqueeze(-1)
    )
    gradient = raw_gradient - raw_gradient.mean(dim=1, keepdim=True)
    valid = torch.isfinite(energies) & torch.isfinite(gradient).all(dim=(1, 2))
    energies = torch.where(valid, energies, torch.full_like(energies, torch.inf))
    gradient = torch.where(
        valid[:, None, None], gradient, torch.full_like(gradient, torch.nan)
    )
    return energies, gradient


def total_energy_and_grad(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return physical LJ-plus-wall energies and analytic ZCOM gradients."""
    lj_energy, lj_gradient = lj_bare_energy_and_grad(x)
    wall_energy, wall_gradient = wall_energy_and_grad(x)
    energy = lj_energy + wall_energy
    gradient = lj_gradient + wall_gradient
    gradient = gradient - gradient.mean(dim=1, keepdim=True)
    valid = torch.isfinite(energy) & torch.isfinite(gradient).all(dim=(1, 2))
    energy = torch.where(valid, energy, torch.full_like(energy, torch.inf))
    gradient = torch.where(
        valid[:, None, None], gradient, torch.full_like(gradient, torch.nan)
    )
    return energy, gradient


def target_energy(x: Tensor, beta: float | Tensor) -> Tensor:
    """Return beta times the physical potential for each sample."""
    energy, _ = total_energy_and_grad(x)
    beta_tensor = _validated_beta(beta, energy.shape[0], energy.device)
    return beta_tensor * energy


def target_score(x: Tensor, beta: float | Tensor) -> Tensor:
    """Return the score, grad_x log p_beta(x), in the ZCOM subspace."""
    _, gradient = total_energy_and_grad(x)
    beta_tensor = _validated_beta(beta, gradient.shape[0], gradient.device)
    if beta_tensor.ndim == 1:
        beta_tensor = beta_tensor[:, None, None]
    return -beta_tensor * gradient


def _validated_beta(
    beta: float | Tensor, batch_size: int, device: torch.device
) -> Tensor:
    value = torch.as_tensor(beta, dtype=torch.float64, device=device)
    if value.ndim > 1 or (value.ndim == 1 and value.numel() != batch_size):
        raise ValueError("beta must be a scalar or one value per sample")
    if not bool(torch.isfinite(value).all()) or bool(torch.any(value <= 0)):
        raise ValueError("beta must be finite and positive")
    return value


def _energy_components(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    lj, _ = lj_bare_energy_and_grad(x)
    wall, _ = wall_energy_and_grad(x)
    return lj + wall, lj, wall


def _clip_gradient(gradient: Tensor, maximum_norm: float) -> Tensor:
    norm = torch.linalg.vector_norm(gradient.reshape(gradient.shape[0], -1), dim=1)
    scale = torch.clamp(maximum_norm / torch.clamp(norm, min=1.0e-300), max=1.0)
    return gradient * scale[:, None, None]


def _finite_state(energy: Tensor, gradient: Tensor | None = None) -> Tensor:
    valid = torch.isfinite(energy)
    if gradient is not None:
        valid &= torch.isfinite(gradient).all(dim=(1, 2))
    return valid


def _torch_rand(
    shape: Sequence[int],
    *,
    device: torch.device,
    generator: torch.Generator,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    return torch.rand(tuple(shape), device=device, dtype=dtype, generator=generator)


def _torch_randn(
    shape: Sequence[int],
    *,
    device: torch.device,
    generator: torch.Generator,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    return torch.randn(tuple(shape), device=device, dtype=dtype, generator=generator)


@torch.no_grad()
def _mala_chunk(
    coordinates: Tensor,
    energies: Tensor,
    beta: float,
    step_size: float,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    current_energy, current_gradient = total_energy_and_grad(coordinates)
    if not bool(_finite_state(current_energy, current_gradient).all()):
        raise RuntimeError("MALA encountered an invalid current state")
    if not torch.allclose(
        energies, current_energy, rtol=1.0e-10, atol=1.0e-10
    ):
        energies = current_energy
    clipped_current = _clip_gradient(
        current_gradient, MALA_GRADIENT_NORM_CLIP
    )
    h = float(step_size)
    noise = _torch_randn(
        coordinates.shape,
        device=coordinates.device,
        generator=generator,
    )
    noise = noise - noise.mean(dim=1, keepdim=True)
    forward_mean = project_zcom(
        coordinates - 0.5 * h * h * beta * clipped_current
    )
    proposal = project_zcom(forward_mean + h * noise)
    proposed_energy, proposed_gradient = total_energy_and_grad(proposal)
    proposed_valid = _finite_state(proposed_energy, proposed_gradient)
    safe_gradient = torch.where(
        proposed_valid[:, None, None],
        proposed_gradient,
        torch.zeros_like(proposed_gradient),
    )
    clipped_proposed = _clip_gradient(safe_gradient, MALA_GRADIENT_NORM_CLIP)
    reverse_mean = project_zcom(
        proposal - 0.5 * h * h * beta * clipped_proposed
    )
    forward_residual = proposal - forward_mean
    reverse_residual = coordinates - reverse_mean
    forward_quadratic = torch.sum(
        forward_residual * forward_residual, dim=(1, 2)
    )
    reverse_quadratic = torch.sum(
        reverse_residual * reverse_residual, dim=(1, 2)
    )
    log_alpha = (
        -beta * (proposed_energy - energies)
        + (forward_quadratic - reverse_quadratic) / (2.0 * h * h)
    )
    uniform = _torch_rand(
        (coordinates.shape[0],),
        device=coordinates.device,
        generator=generator,
    )
    accepted = proposed_valid & (torch.log(uniform) < torch.minimum(
        log_alpha, torch.zeros_like(log_alpha)
    ))
    new_coordinates = torch.where(
        accepted[:, None, None], proposal, coordinates
    )
    new_energies = torch.where(accepted, proposed_energy, energies)
    return new_coordinates, new_energies, accepted


@torch.no_grad()
def mala_propagate(
    coordinates: Tensor,
    energies: Tensor,
    beta: float,
    step_size: float,
    number_of_steps: int,
    generator: torch.Generator,
    *,
    chunk_size: int = MALA_CHUNK_SIZE,
    progress_description: str | None = None,
) -> MALAResult:
    """Run fixed-step Metropolis-adjusted Langevin sweeps."""
    _validate_positions(coordinates)
    if coordinates.shape[0] != energies.shape[0]:
        raise ValueError("coordinate and energy batch sizes differ")
    x = _as_float64_centered(coordinates)
    u = energies.to(device=x.device, dtype=torch.float64).clone()
    accepted_total = 0
    attempted_total = 0
    iterator: Iterable[int] = range(number_of_steps)
    if progress_description and number_of_steps >= 20:
        iterator = tqdm(iterator, desc=progress_description, leave=False)
    for _ in iterator:
        for start in range(0, x.shape[0], chunk_size):
            stop = min(start + chunk_size, x.shape[0])
            new_x, new_u, accepted = _mala_chunk(
                x[start:stop],
                u[start:stop],
                beta,
                step_size,
                generator,
            )
            x[start:stop] = new_x
            u[start:stop] = new_u
            accepted_total += int(accepted.sum().item())
            attempted_total += int(accepted.numel())
    rate = accepted_total / attempted_total if attempted_total else math.nan
    return MALAResult(x, u, rate)


@torch.no_grad()
def tune_mala_step_size(
    auxiliary_coordinates: Tensor,
    beta: float,
    initial_step_size: float,
    tuning_steps: int,
    generator: torch.Generator,
) -> float:
    """Tune h on disposable auxiliary states, never on production states."""
    count = min(TUNER_SUBSET_SIZE, auxiliary_coordinates.shape[0])
    order = torch.randperm(
        auxiliary_coordinates.shape[0],
        device=auxiliary_coordinates.device,
        generator=generator,
    )
    work = auxiliary_coordinates[order[:count]].clone()
    energy, _ = total_energy_and_grad(work)
    log_h = math.log(
        min(max(float(initial_step_size), MALA_MIN_STEP_SIZE), MALA_MAX_STEP_SIZE)
    )
    for iteration in range(tuning_steps):
        h = math.exp(log_h)
        work, energy, accepted = _mala_chunk(
            work, energy, beta, h, generator
        )
        rate = float(accepted.to(torch.float64).mean().item())
        gain = 0.25 / math.sqrt(iteration + 1.0)
        log_h += gain * (rate - MALA_TARGET_ACCEPTANCE)
        log_h = min(
            max(log_h, math.log(MALA_MIN_STEP_SIZE)),
            math.log(MALA_MAX_STEP_SIZE),
        )
    return math.exp(log_h)


def effective_sample_size_from_log_weights(log_weights: Tensor) -> float:
    values = log_weights.to(dtype=torch.float64)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("log weights must be a nonempty one-dimensional tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("log weights must be finite")
    log_sum = torch.logsumexp(values, dim=0)
    log_sum_squared = torch.logsumexp(2.0 * values, dim=0)
    return float(torch.exp(2.0 * log_sum - log_sum_squared).item())


def _normalized_log_weights(log_weights: Tensor) -> Tensor:
    values = log_weights.to(dtype=torch.float64)
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("log weights must be a nonempty one-dimensional tensor")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("log weights must be finite")
    return values - torch.logsumexp(values, dim=0)


def _conditional_ess(
    energies: Tensor,
    log_particle_weights: Tensor,
    delta_beta: float,
) -> float:
    normalized = _normalized_log_weights(log_particle_weights)
    increment = -float(delta_beta) * energies.to(dtype=torch.float64)
    log_first = torch.logsumexp(normalized + increment, dim=0)
    log_second = torch.logsumexp(normalized + 2.0 * increment, dim=0)
    log_cess = math.log(energies.numel()) + 2.0 * log_first - log_second
    return float(torch.exp(log_cess).item())


def _logmeanexp(values: Tensor) -> float:
    return float((torch.logsumexp(values, dim=0) - math.log(values.numel())).item())


def choose_next_beta(
    energies: Tensor,
    current_beta: float,
    beta_end: float,
    target_fraction: float,
    log_particle_weights: Tensor | None = None,
) -> float:
    """Find the largest beta increment retaining the target conditional ESS."""
    if current_beta >= beta_end:
        return float(beta_end)
    target = target_fraction * energies.numel()
    if log_particle_weights is None:
        log_particle_weights = torch.full_like(
            energies, -math.log(energies.numel()), dtype=torch.float64
        )
    if log_particle_weights.shape != energies.shape:
        raise ValueError("particle log weights and energies must have equal shape")

    def ess_at(candidate: float) -> float:
        return _conditional_ess(
            energies,
            log_particle_weights,
            candidate - current_beta,
        )

    if ess_at(beta_end) >= target:
        return float(beta_end)
    low = current_beta
    high = beta_end
    for _ in range(80):
        middle = 0.5 * (low + high)
        if ess_at(middle) >= target:
            low = middle
        else:
            high = middle
    if low <= current_beta + 1.0e-12:
        low = min(beta_end, current_beta + 1.0e-8)
    return float(low)


def systematic_resample(
    weights: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Return fixed-size systematic-resampling parent indices."""
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("weights must be a nonempty one-dimensional array")
    if not np.isfinite(array).all() or np.any(array < 0.0):
        raise ValueError("weights must be finite and nonnegative")
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("weights must have positive sum")
    normalized = array / total
    cumulative = np.cumsum(normalized)
    cumulative[-1] = 1.0
    positions = (rng.random() + np.arange(array.size)) / array.size
    return np.searchsorted(cumulative, positions, side="right").astype(np.int64)


def _normalized_weights_from_log(log_weights: Tensor) -> np.ndarray:
    shifted = log_weights - torch.max(log_weights)
    weights = torch.exp(shifted)
    weights /= weights.sum()
    return weights.detach().cpu().numpy().astype(np.float64, copy=False)


def _random_rotation_matrices(
    count: int, rng: np.random.Generator
) -> np.ndarray:
    quaternion = rng.normal(size=(count, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    w, x, y, z = quaternion.T
    matrices = np.empty((count, 3, 3), dtype=np.float64)
    matrices[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrices[:, 0, 1] = 2.0 * (x * y - z * w)
    matrices[:, 0, 2] = 2.0 * (x * z + y * w)
    matrices[:, 1, 0] = 2.0 * (x * y + z * w)
    matrices[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrices[:, 1, 2] = 2.0 * (y * z - x * w)
    matrices[:, 2, 0] = 2.0 * (x * z - y * w)
    matrices[:, 2, 1] = 2.0 * (y * z + x * w)
    matrices[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return matrices


def random_rotate_and_permute(
    x: np.ndarray | Tensor, seed: int | None = None
) -> np.ndarray | Tensor:
    """Independently rotate and permute each LJ-38 configuration."""
    is_tensor = isinstance(x, torch.Tensor)
    array = x.detach().cpu().numpy() if is_tensor else np.asarray(x)
    if array.ndim == 2:
        array = array[None, ...]
        squeeze = True
    else:
        squeeze = False
    if array.ndim != 3 or array.shape[1:] != (N_ATOMS, 3):
        raise ValueError(f"x must have shape [batch,{N_ATOMS},3] or [{N_ATOMS},3]")
    rng = np.random.default_rng(seed)
    centered = array.astype(np.float64, copy=True)
    centered -= centered.mean(axis=1, keepdims=True)
    rotations = _random_rotation_matrices(centered.shape[0], rng)
    rotated = np.einsum("bij,bkj->bki", rotations, centered)
    output = np.empty_like(rotated)
    for index in range(rotated.shape[0]):
        output[index] = rotated[index, rng.permutation(N_ATOMS)]
    output -= output.mean(axis=1, keepdims=True)
    if squeeze:
        output = output[0]
    if not is_tensor:
        return output
    result = torch.as_tensor(output, dtype=x.dtype, device=x.device)
    return result


def _assert_close(
    actual: float,
    expected: float,
    *,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-10,
    message: str,
) -> None:
    if not math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
        raise AssertionError(f"{message}: got {actual}, expected {expected}")


def _safe_self_test_configuration() -> Tensor:
    rng = np.random.default_rng(BASE_SEED + 19)
    for _ in range(100):
        cloud = _random_compact_cloud(
            rng, radius=2.15, minimum_distance=0.78
        )
        radii = np.linalg.norm(cloud, axis=1)
        outermost = int(np.argmax(radii))
        direction = cloud[outermost] / radii[outermost]
        cloud[outermost] = 3.05 * direction
        cloud -= cloud.mean(axis=0)
        difference = cloud[PAIR_I.numpy()] - cloud[PAIR_J.numpy()]
        minimum_distance = float(np.min(np.linalg.norm(difference, axis=1)))
        maximum_radius = float(np.max(np.linalg.norm(cloud, axis=1)))
        if (
            minimum_distance > 0.50
            and maximum_radius > R_WALL + 0.10
            and np.isfinite(cloud).all()
        ):
            return torch.tensor(cloud[None, ...], dtype=torch.float64)
    raise RuntimeError("could not construct a safe random self-test configuration")


def run_self_tests() -> dict[str, float | bool]:
    """Run mathematical tests and abort immediately on any failure."""
    report: dict[str, float | bool] = {}
    r_min = 2.0 ** (1.0 / 6.0)
    pair = torch.zeros((1, N_ATOMS, 3), dtype=torch.float64)
    pair[0, 1, 0] = r_min
    pair[0, 2:, 0] = torch.arange(
        2, N_ATOMS, dtype=torch.float64
    ) * 100.0
    pair_energy, _ = lj_bare_energy_and_grad(pair)
    far_contribution = float(pair_energy.item()) + 1.0
    if abs(far_contribution) > 1.0e-8:
        raise AssertionError("two-particle LJ minimum test failed")
    report["two_particle_lj_minimum"] = True

    configuration = _safe_self_test_configuration()
    bare_before, _ = lj_bare_energy_and_grad(configuration)
    translation = torch.tensor([[[1.7, -0.4, 2.1]]], dtype=torch.float64)
    bare_after, _ = lj_bare_energy_and_grad(configuration + translation)
    _assert_close(
        float(bare_before),
        float(bare_after),
        message="bare LJ translation invariance failed",
    )
    report["translation_invariance"] = True

    rng = np.random.default_rng(BASE_SEED)
    rotation = torch.tensor(
        _random_rotation_matrices(1, rng), dtype=torch.float64
    )
    rotated = torch.einsum("bij,bkj->bki", rotation, configuration)
    total_before, _ = total_energy_and_grad(configuration)
    total_rotated, _ = total_energy_and_grad(rotated)
    _assert_close(
        float(total_before),
        float(total_rotated),
        message="total-energy rotation invariance failed",
    )
    report["rotation_invariance"] = True

    permutation = torch.tensor(rng.permutation(N_ATOMS), dtype=torch.long)
    permuted_energy, _ = total_energy_and_grad(configuration[:, permutation])
    _assert_close(
        float(total_before),
        float(permuted_energy),
        message="particle-permutation invariance failed",
    )
    report["permutation_invariance"] = True

    projected = project_zcom(configuration + translation)
    com_error = float(torch.max(torch.abs(projected.mean(dim=1))).item())
    if com_error > 1.0e-14:
        raise AssertionError(f"ZCOM projection error is {com_error}")
    report["zcom_error"] = com_error

    _, analytic = total_energy_and_grad(configuration)
    coordinate_count = N_ATOMS * 3
    plus = configuration.repeat(coordinate_count, 1, 1)
    minus = configuration.repeat(coordinate_count, 1, 1)
    flat_plus = plus.reshape(coordinate_count, -1)
    flat_minus = minus.reshape(coordinate_count, -1)
    diagonal = torch.arange(coordinate_count)
    flat_plus[diagonal, diagonal] += FINITE_DIFFERENCE_STEP
    flat_minus[diagonal, diagonal] -= FINITE_DIFFERENCE_STEP
    plus_energy, _ = total_energy_and_grad(plus)
    minus_energy, _ = total_energy_and_grad(minus)
    finite_difference = (
        (plus_energy - minus_energy) / (2.0 * FINITE_DIFFERENCE_STEP)
    ).reshape(1, N_ATOMS, 3)
    relative_error = float(
        (
            torch.linalg.vector_norm(finite_difference - analytic)
            / torch.clamp(torch.linalg.vector_norm(analytic), min=1.0e-12)
        ).item()
    )
    print(f"Self-test finite-difference relative error: {relative_error:.3e}")
    if relative_error > FINITE_DIFFERENCE_RELATIVE_TOLERANCE:
        raise AssertionError(
            f"analytic gradient relative error {relative_error:.3e} exceeds "
            f"{FINITE_DIFFERENCE_RELATIVE_TOLERANCE:.3e}"
        )
    report["finite_difference_relative_error"] = relative_error

    equal_indices = systematic_resample(np.ones(17), np.random.default_rng(2))
    if not np.array_equal(equal_indices, np.arange(17)):
        raise AssertionError("systematic resampling failed for equal weights")
    one_hot = np.zeros(17)
    one_hot[5] = 1.0
    if not np.all(
        systematic_resample(one_hot, np.random.default_rng(3)) == 5
    ):
        raise AssertionError("systematic resampling failed for a point mass")
    report["systematic_resampling"] = True

    test_energies = torch.linspace(-3.0, 4.0, 101, dtype=torch.float64)
    uniform_log_weights = torch.full(
        (101,), -math.log(101), dtype=torch.float64
    )
    test_beta = choose_next_beta(
        test_energies,
        current_beta=1.0,
        beta_end=5.0,
        target_fraction=0.95,
        log_particle_weights=uniform_log_weights,
    )
    test_cess = _conditional_ess(
        test_energies, uniform_log_weights, test_beta - 1.0
    )
    if not math.isclose(test_cess / 101.0, 0.95, rel_tol=2.0e-9):
        raise AssertionError("weighted conditional-ESS beta search failed")
    increment = -0.125 * test_energies
    weighted_log_z = float(
        torch.logsumexp(uniform_log_weights + increment, dim=0).item()
    )
    if not math.isclose(
        weighted_log_z, _logmeanexp(increment), rel_tol=1.0e-12
    ):
        raise AssertionError("weighted log-normalization update failed")
    report["weighted_smc_algebra"] = True

    rotations = _random_rotation_matrices(100, np.random.default_rng(4))
    orthogonality = np.max(
        np.abs(
            np.einsum("bji,bjk->bik", rotations, rotations)
            - np.eye(3)[None, ...]
        )
    )
    determinant_error = np.max(np.abs(np.linalg.det(rotations) - 1.0))
    if orthogonality > 1.0e-12 or determinant_error > 1.0e-12:
        raise AssertionError("Haar SO(3) construction failed")
    report["rotation_orthogonality_error"] = float(orthogonality)
    report["rotation_determinant_error"] = float(determinant_error)
    print("All mathematical self-tests passed.")
    return report


def _minimum_pair_distance(x: Tensor) -> Tensor:
    _validate_positions(x)
    pair_i, pair_j = _pair_indices_for_device(x.device)
    displacement = x[:, pair_i, :] - x[:, pair_j, :]
    squared = torch.sum(displacement * displacement, dim=-1)
    return torch.sqrt(torch.clamp(squared, min=0.0)).min(dim=1).values


@torch.no_grad()
def _fire_chunk(
    coordinates: Tensor,
    *,
    tolerance: float,
    maximum_iterations: int,
    dt_initial: float = FIRE_DT_INITIAL,
    dt_maximum: float = FIRE_DT_MAXIMUM,
    maximum_atom_displacement: float = FIRE_MAX_ATOM_DISPLACEMENT,
) -> FireResult:
    x = _as_float64_centered(coordinates).clone()
    count = x.shape[0]
    velocity = torch.zeros_like(x)
    dt = torch.full(
        (count,), dt_initial, dtype=torch.float64, device=x.device
    )
    alpha = torch.full(
        (count,), FIRE_ALPHA_INITIAL, dtype=torch.float64, device=x.device
    )
    positive_steps = torch.zeros(count, dtype=torch.int64, device=x.device)
    converged = torch.zeros(count, dtype=torch.bool, device=x.device)
    failed = torch.zeros(count, dtype=torch.bool, device=x.device)
    collision_detected = torch.zeros(
        count, dtype=torch.bool, device=x.device
    )
    nonfinite_detected = torch.zeros(
        count, dtype=torch.bool, device=x.device
    )
    iterations = torch.zeros(count, dtype=torch.int64, device=x.device)
    best_max_force = torch.full(
        (count,), torch.inf, dtype=torch.float64, device=x.device
    )
    best_energy = torch.full_like(best_max_force, torch.inf)
    best_x = x.clone()

    for _ in range(maximum_iterations):
        energy, gradient = lj_bare_energy_and_grad(x)
        force = -gradient
        max_force = torch.linalg.vector_norm(force, dim=-1).max(dim=1).values
        minimum_distance = _minimum_pair_distance(x)
        finite = _finite_state(energy, gradient) & torch.isfinite(max_force)
        collided = minimum_distance < FIRE_COLLISION_DISTANCE
        collision_detected |= collided
        nonfinite_detected |= ~finite
        invalid_current = (~finite) | collided
        failed |= invalid_current
        improved = (~invalid_current) & (max_force < best_max_force)
        best_x = torch.where(improved[:, None, None], x, best_x)
        best_energy = torch.where(improved, energy, best_energy)
        best_max_force = torch.where(improved, max_force, best_max_force)
        converged |= (~failed) & (max_force < tolerance)
        active = ~(failed | converged)
        if not bool(active.any()):
            break
        iterations += active.to(torch.int64)

        active3 = active[:, None, None]
        velocity = torch.where(
            active3,
            velocity + dt[:, None, None] * force,
            velocity,
        )
        power = torch.sum(velocity * force, dim=(1, 2))
        positive = active & (power > 0.0)
        nonpositive = active & ~positive
        positive_steps = torch.where(
            positive, positive_steps + 1, torch.zeros_like(positive_steps)
        )
        accelerate = positive & (positive_steps > FIRE_N_MIN)
        dt = torch.where(
            accelerate,
            torch.clamp(dt * FIRE_F_INC, max=dt_maximum),
            dt,
        )
        alpha = torch.where(accelerate, alpha * FIRE_F_ALPHA, alpha)
        dt = torch.where(
            nonpositive,
            torch.clamp(dt * FIRE_F_DEC, min=FIRE_DT_MINIMUM),
            dt,
        )
        alpha = torch.where(
            nonpositive,
            torch.full_like(alpha, FIRE_ALPHA_INITIAL),
            alpha,
        )
        velocity = torch.where(
            nonpositive[:, None, None], torch.zeros_like(velocity), velocity
        )

        velocity_norm = torch.linalg.vector_norm(
            velocity.reshape(count, -1), dim=1
        )
        force_norm = torch.linalg.vector_norm(force.reshape(count, -1), dim=1)
        safe_force_norm = torch.clamp(force_norm, min=1.0e-300)
        mixed_velocity = (
            (1.0 - alpha[:, None, None]) * velocity
            + alpha[:, None, None]
            * velocity_norm[:, None, None]
            * force
            / safe_force_norm[:, None, None]
        )
        velocity = torch.where(active3, mixed_velocity, velocity)
        displacement = dt[:, None, None] * velocity
        atom_displacement = torch.linalg.vector_norm(displacement, dim=-1)
        largest = atom_displacement.max(dim=1).values
        displacement_scale = torch.clamp(
            maximum_atom_displacement
            / torch.clamp(largest, min=1.0e-300),
            max=1.0,
        )
        displacement *= displacement_scale[:, None, None]
        trial = project_zcom(x + displacement)
        trial_energy, trial_gradient = lj_bare_energy_and_grad(trial)
        trial_force = -trial_gradient
        trial_max_force = torch.linalg.vector_norm(
            trial_force, dim=-1
        ).max(dim=1).values
        trial_minimum_distance = _minimum_pair_distance(trial)
        trial_finite = (
            _finite_state(trial_energy, trial_gradient)
            & torch.isfinite(trial_max_force)
        )
        trial_collision = trial_minimum_distance < FIRE_COLLISION_DISTANCE
        unsafe = active & ((~trial_finite) | trial_collision)
        collision_detected |= active & trial_collision
        nonfinite_detected |= active & ~trial_finite
        exhausted = unsafe & (dt <= FIRE_DT_MINIMUM * (1.0 + 1.0e-12))
        failed |= exhausted
        accepted_trial = active & ~unsafe
        x = torch.where(accepted_trial[:, None, None], trial, x)
        velocity = torch.where(
            unsafe[:, None, None], torch.zeros_like(velocity), velocity
        )
        dt = torch.where(
            unsafe,
            torch.clamp(dt * FIRE_F_DEC, min=FIRE_DT_MINIMUM),
            dt,
        )
        alpha = torch.where(
            unsafe,
            torch.full_like(alpha, FIRE_ALPHA_INITIAL),
            alpha,
        )
        positive_steps = torch.where(
            unsafe, torch.zeros_like(positive_steps), positive_steps
        )

    energy, gradient = lj_bare_energy_and_grad(x)
    max_force = torch.linalg.vector_norm(-gradient, dim=-1).max(dim=1).values
    finite = _finite_state(energy, gradient) & torch.isfinite(max_force)
    collided = _minimum_pair_distance(x) < FIRE_COLLISION_DISTANCE
    collision_detected |= collided
    nonfinite_detected |= ~finite
    improved = finite & ~collided & (max_force < best_max_force)
    best_x = torch.where(improved[:, None, None], x, best_x)
    best_energy = torch.where(improved, energy, best_energy)
    best_max_force = torch.where(improved, max_force, best_max_force)
    use_best = torch.isfinite(best_max_force) & (
        (~finite) | collided | (best_max_force < max_force)
    )
    x = torch.where(use_best[:, None, None], best_x, x)
    energy, gradient = lj_bare_energy_and_grad(x)
    max_force = torch.linalg.vector_norm(-gradient, dim=-1).max(dim=1).values
    finite = _finite_state(energy, gradient) & torch.isfinite(max_force)
    collided = _minimum_pair_distance(x) < FIRE_COLLISION_DISTANCE
    converged = (max_force < tolerance) & finite & ~collided
    return FireResult(
        x,
        energy,
        max_force,
        converged,
        collision_detected,
        nonfinite_detected,
        iterations,
        torch.zeros(count, dtype=torch.bool, device=x.device),
    )


@torch.no_grad()
def batched_fire_quench(
    coordinates: Tensor,
    *,
    tolerance: float = FIRE_FORCE_TOLERANCE,
    maximum_iterations: int = FIRE_MAX_ITERATIONS,
    chunk_size: int = FIRE_CHUNK_SIZE,
) -> FireResult:
    """Minimize the bare LJ potential with a batched FIRE optimizer."""
    _validate_positions(coordinates)
    x_parts: list[Tensor] = []
    e_parts: list[Tensor] = []
    f_parts: list[Tensor] = []
    c_parts: list[Tensor] = []
    collision_parts: list[Tensor] = []
    nonfinite_parts: list[Tensor] = []
    iteration_parts: list[Tensor] = []
    retry_parts: list[Tensor] = []
    for start in range(0, coordinates.shape[0], chunk_size):
        stop = min(start + chunk_size, coordinates.shape[0])
        result = _fire_chunk(
            coordinates[start:stop],
            tolerance=tolerance,
            maximum_iterations=maximum_iterations,
        )
        retry_mask = (
            ~result.converged
            & torch.isfinite(result.coordinates).all(dim=(1, 2))
            & torch.isfinite(result.energies)
            & (_minimum_pair_distance(result.coordinates) >= FIRE_COLLISION_DISTANCE)
        )
        if bool(retry_mask.any()):
            retry = _fire_chunk(
                result.coordinates[retry_mask],
                tolerance=tolerance,
                maximum_iterations=max(
                    maximum_iterations, FIRE_RETRY_MAX_ITERATIONS
                ),
                dt_initial=FIRE_RETRY_DT_INITIAL,
                dt_maximum=FIRE_RETRY_DT_MAXIMUM,
                maximum_atom_displacement=(
                    FIRE_RETRY_MAX_ATOM_DISPLACEMENT
                ),
            )
            retry_indices = torch.where(retry_mask)[0]
            old_force = result.max_forces[retry_indices]
            use_retry = retry.converged | (
                torch.isfinite(retry.max_forces)
                & (retry.max_forces < old_force)
            )
            chosen_indices = retry_indices[use_retry]
            if chosen_indices.numel():
                result.coordinates[chosen_indices] = retry.coordinates[use_retry]
                result.energies[chosen_indices] = retry.energies[use_retry]
                result.max_forces[chosen_indices] = retry.max_forces[use_retry]
                result.converged[chosen_indices] = retry.converged[use_retry]
            result.collision_detected[retry_indices] |= (
                retry.collision_detected
            )
            result.nonfinite_detected[retry_indices] |= (
                retry.nonfinite_detected
            )
            result.iterations[retry_indices] += retry.iterations
            result.retry_attempted[retry_indices] = True
        x_parts.append(result.coordinates)
        e_parts.append(result.energies)
        f_parts.append(result.max_forces)
        c_parts.append(result.converged)
        collision_parts.append(result.collision_detected)
        nonfinite_parts.append(result.nonfinite_detected)
        iteration_parts.append(result.iterations)
        retry_parts.append(result.retry_attempted)
    return FireResult(
        torch.cat(x_parts, dim=0),
        torch.cat(e_parts, dim=0),
        torch.cat(f_parts, dim=0),
        torch.cat(c_parts, dim=0),
        torch.cat(collision_parts, dim=0),
        torch.cat(nonfinite_parts, dim=0),
        torch.cat(iteration_parts, dim=0),
        torch.cat(retry_parts, dim=0),
    )


def _nearest_neighbor_scale(coordinates: np.ndarray) -> np.ndarray:
    centered = coordinates.astype(np.float64, copy=True)
    centered -= centered.mean(axis=0)
    difference = centered[:, None, :] - centered[None, :, :]
    distance = np.linalg.norm(difference, axis=-1)
    distance[distance == 0.0] = np.inf
    nearest = float(np.min(distance))
    if not math.isfinite(nearest) or nearest <= 0.0:
        raise RuntimeError("procedural seed has invalid nearest-neighbor distance")
    return centered * ((2.0 ** (1.0 / 6.0)) / nearest)


def _pair_distance_fingerprint(coordinates: np.ndarray) -> np.ndarray:
    difference = coordinates[PAIR_I.numpy()] - coordinates[PAIR_J.numpy()]
    return np.sort(np.linalg.norm(difference, axis=1))


def _construct_fcc_seed(device: torch.device) -> tuple[Tensor, dict[str, Any]]:
    atoms = Octahedron("Ar", length=4, cutoff=1)
    if len(atoms) != N_ATOMS:
        raise RuntimeError(
            f"ASE Octahedron(4,1) produced {len(atoms)} atoms, expected {N_ATOMS}"
        )
    base = _nearest_neighbor_scale(np.asarray(atoms.positions))
    trials = np.stack([base * scale for scale in FCC_SCALE_TRIALS])
    tensor = torch.tensor(trials, dtype=torch.float64, device=device)
    result = batched_fire_quench(
        tensor,
        tolerance=FIRE_FORCE_TOLERANCE,
        maximum_iterations=FIRE_SEED_MAX_ITERATIONS,
    )
    valid_energy = torch.where(
        result.converged, result.energies, torch.full_like(result.energies, torch.inf)
    )
    best = int(torch.argmin(valid_energy).item())
    best_energy = float(valid_energy[best].item())
    diagnostics = {
        "trial_scales": list(FCC_SCALE_TRIALS),
        "trial_energies": result.energies.detach().cpu().tolist(),
        "trial_max_forces": result.max_forces.detach().cpu().tolist(),
        "trial_converged": result.converged.detach().cpu().tolist(),
        "trial_collision_detected": (
            result.collision_detected.detach().cpu().tolist()
        ),
        "trial_nonfinite_detected": (
            result.nonfinite_detected.detach().cpu().tolist()
        ),
        "trial_iterations": result.iterations.detach().cpu().tolist(),
        "trial_retry_attempted": (
            result.retry_attempted.detach().cpu().tolist()
        ),
        "selected_index": best,
        "selected_bare_energy": best_energy,
    }
    if not math.isfinite(best_energy) or best_energy >= -173.5:
        raise RuntimeError(
            "FCC seed construction or quenching failed: the best bare LJ "
            f"energy was {best_energy:.8f}, but U_FCC < -173.5 is required."
        )
    return result.coordinates[best].detach(), diagnostics


def _farthest_point_subset(points: np.ndarray, count: int, start: int) -> np.ndarray:
    selected = [int(start)]
    minimum = np.linalg.norm(points - points[start], axis=1)
    minimum[start] = -np.inf
    while len(selected) < count:
        candidate = int(np.argmax(minimum))
        selected.append(candidate)
        distance = np.linalg.norm(points - points[candidate], axis=1)
        minimum = np.minimum(minimum, distance)
        minimum[selected] = -np.inf
    return np.asarray(selected, dtype=np.int64)


def _icosahedral_outer_selections(
    shell: np.ndarray, rng: np.random.Generator, random_count: int
) -> list[np.ndarray]:
    selections: list[np.ndarray] = []
    directions = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for direction in directions:
        projection = shell @ direction
        selections.append(np.argsort(projection)[-25:].astype(np.int64))
    for start in range(min(12, shell.shape[0])):
        selections.append(_farthest_point_subset(shell, 25, start))
    for _ in range(random_count):
        selections.append(rng.choice(shell.shape[0], size=25, replace=False))
    unique: dict[tuple[int, ...], np.ndarray] = {}
    for selection in selections:
        key = tuple(sorted(int(value) for value in selection))
        unique[key] = np.asarray(key, dtype=np.int64)
    return list(unique.values())


def _construct_icosahedral_seed(
    fcc_seed: Tensor,
    device: torch.device,
    rng: np.random.Generator,
    *,
    paper_scale: bool,
) -> tuple[Tensor, dict[str, Any]]:
    atoms = Icosahedron("Ar", noshells=3)
    if len(atoms) != 55:
        raise RuntimeError(
            f"ASE Icosahedron(3) produced {len(atoms)} atoms, expected 55"
        )
    positions = _nearest_neighbor_scale(np.asarray(atoms.positions))
    tags = np.asarray(atoms.get_tags())
    core = positions[tags <= 2]
    shell = positions[tags == 3]
    if core.shape != (13, 3) or shell.shape != (42, 3):
        radius = np.linalg.norm(positions, axis=1)
        order = np.argsort(radius)
        core = positions[order[:13]]
        shell = positions[order[13:]]
    random_count = (
        ICO_RANDOM_CANDIDATES_PAPER if paper_scale else ICO_RANDOM_CANDIDATES_PILOT
    )
    selections = _icosahedral_outer_selections(shell, rng, random_count)
    candidates = []
    for selection in selections:
        candidate = np.concatenate((core, shell[selection]), axis=0)
        candidates.append(_nearest_neighbor_scale(candidate))
    candidate_tensor = torch.tensor(
        np.stack(candidates), dtype=torch.float64, device=device
    )
    result = batched_fire_quench(
        candidate_tensor,
        tolerance=FIRE_FORCE_TOLERANCE,
        maximum_iterations=FIRE_SEED_MAX_ITERATIONS,
    )
    fcc_fp = _pair_distance_fingerprint(fcc_seed.detach().cpu().numpy())
    fingerprint_distances = []
    for quenched in result.coordinates.detach().cpu().numpy():
        fingerprint_distances.append(
            float(
                np.sqrt(
                    np.mean(
                        (
                            _pair_distance_fingerprint(quenched)
                            - fcc_fp
                        )
                        ** 2
                    )
                )
            )
        )
    eligible = result.converged.detach().cpu().numpy() & (
        np.asarray(fingerprint_distances) > ICO_FINGERPRINT_MIN_DISTANCE
    )
    if not np.any(eligible):
        raise RuntimeError(
            "No converged 38-atom icosahedral candidate remained structurally "
            "distinct from the FCC seed."
        )
    energy_array = result.energies.detach().cpu().numpy()
    selected = int(np.argmin(np.where(eligible, energy_array, np.inf)))
    diagnostics = {
        "candidate_count": len(candidates),
        "candidate_energies": energy_array.tolist(),
        "candidate_max_forces": result.max_forces.detach().cpu().tolist(),
        "candidate_converged": result.converged.detach().cpu().tolist(),
        "candidate_collision_detected": (
            result.collision_detected.detach().cpu().tolist()
        ),
        "candidate_nonfinite_detected": (
            result.nonfinite_detected.detach().cpu().tolist()
        ),
        "candidate_iterations": result.iterations.detach().cpu().tolist(),
        "candidate_retry_attempted": (
            result.retry_attempted.detach().cpu().tolist()
        ),
        "fcc_fingerprint_rms": fingerprint_distances,
        "selected_index": selected,
        "selected_bare_energy": float(energy_array[selected]),
    }
    return result.coordinates[selected].detach(), diagnostics


def _random_compact_cloud(
    rng: np.random.Generator,
    *,
    radius: float = LIQUID_INITIAL_RADIUS,
    minimum_distance: float = LIQUID_MIN_INITIAL_DISTANCE,
) -> np.ndarray:
    points: list[np.ndarray] = []
    for atom_index in range(N_ATOMS):
        accepted = False
        candidate = np.zeros(3, dtype=np.float64)
        for _ in range(50000):
            direction = rng.normal(size=3)
            norm = np.linalg.norm(direction)
            if norm == 0.0:
                continue
            candidate = direction / norm
            candidate *= radius * (rng.random() ** (1.0 / 3.0))
            if not points:
                accepted = True
            else:
                distance = np.linalg.norm(np.asarray(points) - candidate, axis=1)
                accepted = bool(np.all(distance >= minimum_distance))
            if accepted:
                points.append(candidate)
                break
        if not accepted:
            raise RuntimeError(
                f"could not place atom {atom_index} in a compact liquid seed"
            )
    cloud = np.asarray(points, dtype=np.float64)
    cloud -= cloud.mean(axis=0)
    return cloud


def _make_liquid_seed_pool(
    device: torch.device,
    rng: np.random.Generator,
    generator: torch.Generator,
) -> tuple[Tensor, dict[str, Any]]:
    clouds = np.stack(
        [_random_compact_cloud(rng) for _ in range(LIQUID_BASE_POOL_SIZE)]
    )
    coordinates = torch.tensor(clouds, dtype=torch.float64, device=device)
    energies, _ = total_energy_and_grad(coordinates)
    initial_h = 0.002
    relaxed = mala_propagate(
        coordinates,
        energies,
        beta=BETA_START,
        step_size=initial_h,
        number_of_steps=LIQUID_RELAXATION_STEPS,
        generator=generator,
        progress_description="Relaxing liquid seeds",
    )
    diagnostics = {
        "seed_count": LIQUID_BASE_POOL_SIZE,
        "initial_energies": energies.detach().cpu().tolist(),
        "relaxed_energies": relaxed.energies.detach().cpu().tolist(),
        "acceptance_rate": relaxed.acceptance_rate,
        "step_size": initial_h,
    }
    return relaxed.coordinates.detach(), diagnostics


def _balanced_family_ids(population: int) -> np.ndarray:
    family = np.arange(population, dtype=np.int64) % 3
    return family.astype(np.int8)


def _assemble_initial_population(
    fcc_seed: Tensor,
    ico_seed: Tensor,
    liquid_pool: Tensor,
    *,
    run_id: int,
    population: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    family = _balanced_family_ids(population)
    base = np.empty((population, N_ATOMS, 3), dtype=np.float64)
    fcc_np = fcc_seed.detach().cpu().numpy()
    ico_np = ico_seed.detach().cpu().numpy()
    liquid_np = liquid_pool.detach().cpu().numpy()
    for index, family_id in enumerate(family):
        if family_id == FCC:
            base[index] = fcc_np
        elif family_id == ICOSAHEDRAL:
            base[index] = ico_np
        else:
            base[index] = liquid_np[int(rng.integers(liquid_np.shape[0]))]
    base += rng.normal(scale=INITIAL_NOISE_STD, size=base.shape)
    base = np.asarray(random_rotate_and_permute(base, seed=int(rng.integers(2**31))))
    base -= base.mean(axis=1, keepdims=True)
    coordinates = torch.tensor(base, dtype=torch.float64, device=device)
    ancestry_start = run_id * population
    ancestry = torch.arange(
        ancestry_start,
        ancestry_start + population,
        dtype=torch.int64,
        device=device,
    )
    family_tensor = torch.tensor(family, dtype=torch.int8, device=device)
    return coordinates, ancestry, family_tensor


def _spherical_harmonic(
    degree: int,
    order: int,
    polar: np.ndarray,
    azimuth: np.ndarray,
) -> np.ndarray:
    if hasattr(special, "sph_harm_y"):
        return np.asarray(
            special.sph_harm_y(degree, order, polar, azimuth),
            dtype=np.complex128,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return np.asarray(
            special.sph_harm(order, degree, azimuth, polar),
            dtype=np.complex128,
        )


def _local_steinhardt_single(
    coordinates: np.ndarray,
    *,
    cutoff: float = NEIGHBOR_CUTOFF,
) -> tuple[np.ndarray, int]:
    centered = np.asarray(coordinates, dtype=np.float64)
    centered = centered - centered.mean(axis=0)
    difference = centered[None, :, :] - centered[:, None, :]
    distance = np.linalg.norm(difference, axis=-1)
    descriptor = np.zeros(11, dtype=np.float64)
    atoms_without_neighbors = 0
    neighbor_data: list[tuple[np.ndarray, np.ndarray] | None] = []
    for atom in range(N_ATOMS):
        neighbors = np.where(
            (distance[atom] > 0.0) & (distance[atom] < cutoff)
        )[0]
        if neighbors.size == 0:
            neighbor_data.append(None)
            atoms_without_neighbors += 1
            continue
        vectors = difference[atom, neighbors]
        radii = np.linalg.norm(vectors, axis=1)
        unit = vectors / radii[:, None]
        polar = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
        azimuth = np.mod(np.arctan2(unit[:, 1], unit[:, 0]), 2.0 * np.pi)
        neighbor_data.append((polar, azimuth))

    for offset, degree in enumerate(range(2, 13)):
        local_values = np.zeros(N_ATOMS, dtype=np.float64)
        normalization = 4.0 * np.pi / (2 * degree + 1)
        for atom, angles in enumerate(neighbor_data):
            if angles is None:
                continue
            polar, azimuth = angles
            squared_magnitude = 0.0
            for order in range(-degree, degree + 1):
                q_lm = np.mean(
                    _spherical_harmonic(
                        degree, order, polar=polar, azimuth=azimuth
                    )
                )
                squared_magnitude += float(np.abs(q_lm) ** 2)
            local_values[atom] = math.sqrt(
                max(0.0, normalization * squared_magnitude)
            )
        descriptor[offset] = float(np.mean(local_values))
    return descriptor, atoms_without_neighbors


def compute_structural_descriptors(
    quenched_coordinates: Tensor | np.ndarray,
    inherent_energies: Tensor | np.ndarray,
    convergence_flags: Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute [inherent energy,Q2,...,Q12] and no-neighbor diagnostics."""
    if isinstance(quenched_coordinates, torch.Tensor):
        coordinates = quenched_coordinates.detach().cpu().numpy()
    else:
        coordinates = np.asarray(quenched_coordinates)
    if isinstance(inherent_energies, torch.Tensor):
        energies = inherent_energies.detach().cpu().numpy()
    else:
        energies = np.asarray(inherent_energies)
    if isinstance(convergence_flags, torch.Tensor):
        converged = convergence_flags.detach().cpu().numpy().astype(bool)
    else:
        converged = np.asarray(convergence_flags, dtype=bool)
    if coordinates.ndim != 3 or coordinates.shape[1:] != (N_ATOMS, 3):
        raise ValueError("quenched coordinates have an invalid shape")
    features = np.full((coordinates.shape[0], 12), np.nan, dtype=np.float64)
    no_neighbors = np.zeros(coordinates.shape[0], dtype=np.int64)
    for index in tqdm(
        range(coordinates.shape[0]), desc="Steinhardt descriptors", leave=False
    ):
        if not converged[index] or not np.isfinite(energies[index]):
            continue
        q_values, missing = _local_steinhardt_single(coordinates[index])
        features[index, 0] = float(energies[index])
        features[index, 1:] = q_values
        no_neighbors[index] = missing
    return features, no_neighbors


def _classifier_predict(
    descriptors: np.ndarray, model: Mapping[str, Any]
) -> np.ndarray:
    output = np.full(descriptors.shape[0], UNCLASSIFIED, dtype=np.int8)
    valid = np.isfinite(descriptors).all(axis=1)
    if np.any(valid):
        scaled = model["scaler"].transform(descriptors[valid])
        projected = model["pca"].transform(scaled)
        clusters = model["kmeans"].predict(projected)
        mapping = model["cluster_to_physical"]
        output[valid] = np.asarray(
            [mapping[int(cluster)] for cluster in clusters], dtype=np.int8
        )
    return output


def fit_basin_classifier(
    training_descriptors: np.ndarray,
    fcc_descriptor: np.ndarray,
    ico_descriptor: np.ndarray,
    *,
    random_state: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    valid = np.isfinite(training_descriptors).all(axis=1)
    training = np.asarray(training_descriptors[valid], dtype=np.float64)
    if training.shape[0] < 30:
        raise RuntimeError(
            f"only {training.shape[0]} converged descriptor rows are available"
        )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(training)
    pca = PCA(n_components=3, random_state=random_state)
    projected = pca.fit_transform(scaled)
    kmeans = KMeans(n_clusters=3, n_init=50, random_state=random_state)
    kmeans.fit(projected)

    seed_rows = np.stack((fcc_descriptor, ico_descriptor))
    seed_clusters = kmeans.predict(pca.transform(scaler.transform(seed_rows)))
    seeds_separated = bool(seed_clusters[0] != seed_clusters[1])
    cluster_to_physical: dict[int, int] = {}
    if seeds_separated:
        cluster_to_physical[int(seed_clusters[0])] = FCC
        cluster_to_physical[int(seed_clusters[1])] = ICOSAHEDRAL
        remaining = ({0, 1, 2} - set(cluster_to_physical)).pop()
        cluster_to_physical[int(remaining)] = LIQUID
    else:
        cluster_medians = []
        for cluster in range(3):
            rows = training[kmeans.labels_ == cluster]
            cluster_medians.append(float(np.median(rows[:, 0])))
        order = np.argsort(cluster_medians)
        cluster_to_physical = {
            int(order[0]): FCC,
            int(order[1]): ICOSAHEDRAL,
            int(order[2]): LIQUID,
        }

    physical_labels = np.asarray(
        [cluster_to_physical[int(value)] for value in kmeans.labels_],
        dtype=np.int8,
    )
    medians: dict[str, dict[str, float]] = {}
    widths: dict[str, float] = {}
    for physical in (FCC, ICOSAHEDRAL, LIQUID):
        rows = training[physical_labels == physical]
        if rows.size == 0:
            medians[FAMILY_NAMES[physical]] = {}
            widths[FAMILY_NAMES[physical]] = math.nan
            continue
        medians[FAMILY_NAMES[physical]] = {
            "inherent_energy": float(np.median(rows[:, 0])),
            "Q4": float(np.median(rows[:, 3])),
            "Q6": float(np.median(rows[:, 5])),
            "Q8": float(np.median(rows[:, 7])),
        }
        widths[FAMILY_NAMES[physical]] = float(
            np.percentile(rows[:, 0], 75) - np.percentile(rows[:, 0], 25)
        )
    order_consistent = False
    crystallinity_order_consistent = False
    if all(medians[name] for name in FAMILY_NAMES.values()):
        order_consistent = (
            medians["FCC"]["inherent_energy"]
            <= medians["ICOSAHEDRAL"]["inherent_energy"]
            <= medians["LIQUID"]["inherent_energy"]
        )
        crystallinity = {
            name: math.sqrt(
                medians[name]["Q4"] ** 2
                + medians[name]["Q6"] ** 2
                + medians[name]["Q8"] ** 2
            )
            for name in FAMILY_NAMES.values()
        }
        crystallinity_order_consistent = (
            crystallinity["FCC"]
            >= crystallinity["ICOSAHEDRAL"]
            >= crystallinity["LIQUID"]
        )
    finite_widths = {
        name: value for name, value in widths.items() if math.isfinite(value)
    }
    liquid_energy_broadest = bool(
        len(finite_widths) == 3
        and widths["LIQUID"] >= max(widths["FCC"], widths["ICOSAHEDRAL"])
    )
    model = {
        "format_version": CLASSIFIER_FORMAT_VERSION,
        "feature_names": ["inherent_energy"]
        + [f"Q{degree}" for degree in range(2, 13)],
        "neighbor_cutoff": NEIGHBOR_CUTOFF,
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "cluster_to_physical": cluster_to_physical,
        "physical_names": FAMILY_NAMES,
        "seed_descriptors": {
            "fcc": np.asarray(fcc_descriptor, dtype=np.float64),
            "icosahedral": np.asarray(ico_descriptor, dtype=np.float64),
        },
        "seed_clusters": seed_clusters.astype(np.int64),
        "library_versions": {
            "numpy": np.__version__,
            "scipy": importlib.import_module("scipy").__version__,
            "scikit_learn": importlib.import_module("sklearn").__version__,
        },
    }
    diagnostics = {
        "training_rows": int(training.shape[0]),
        "seed_clusters": seed_clusters.tolist(),
        "seeds_separated": seeds_separated,
        "cluster_medians": medians,
        "energy_iqr": widths,
        "energy_order_consistent": order_consistent,
        "crystallinity_order_consistent": crystallinity_order_consistent,
        "liquid_energy_broadest": liquid_energy_broadest,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }
    return model, diagnostics


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(_json_ready(dict(payload)), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_joblib(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        joblib.dump(payload, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_figure(path: Path, figure: plt.Figure) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, dpi=180, bbox_inches="tight")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        plt.close(figure)
        if temporary.exists():
            temporary.unlink()


def _config_fingerprint(config: Config) -> str:
    scientific_constants = {
        "config": asdict(config),
        "declared_constants": _declared_config_constants(),
    }
    encoded = json.dumps(
        scientific_constants, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _declared_config_constants() -> dict[str, Any]:
    allowed = (str, int, float, bool, type(None))
    result: dict[str, Any] = {}
    for name, value in globals().items():
        if not name.isupper():
            continue
        if isinstance(value, allowed):
            result[name] = value
        elif isinstance(value, tuple) and all(
            isinstance(item, allowed) for item in value
        ):
            result[name] = list(value)
        elif isinstance(value, dict) and all(
            isinstance(key, (str, int)) and isinstance(item, allowed)
            for key, item in value.items()
        ):
            result[name] = dict(value)
    return result


def _target_spec_payload(
    config: Config,
    *,
    selected_beta: float | None = None,
    selected_temperature: float | None = None,
) -> dict[str, Any]:
    return {
        "format_version": TARGET_SPEC_FORMAT_VERSION,
        "description": (
            "Standard 38-particle Lennard-Jones cluster in a smooth finite "
            "flat-bottom spherical container; this is not an unconstrained "
            "free-space distribution."
        ),
        "n_particles": N_ATOMS,
        "dimension": DIMENSION,
        "units": {"epsilon": 1.0, "sigma": 1.0, "k_B": 1.0},
        "bare_lj": "4 * sum_{i<j} (r_ij^-12 - r_ij^-6), no cutoff",
        "wall": "K_WALL * sum_i relu(||x_i|| - R_WALL)^4",
        "R_WALL": R_WALL,
        "K_WALL": K_WALL,
        "total_potential": "U_LJ + U_wall",
        "target_energy": "beta * (U_LJ + U_wall)",
        "zcom_rule": "x <- x - mean(x, atom_dimension)",
        "beta_start": config.beta_start,
        "beta_end": config.beta_end,
        "population_method": (
            "Weighted resample-move SMC: common beta increments use "
            "conditional ESS; normalized particle weights are accumulated "
            "and resampled independently only below the configured total-ESS "
            "threshold. Saved analysis snapshots are independent equal-weight "
            "resamples and do not alter the continuing populations."
        ),
        "conditional_ess_target_fraction": config.ess_target_fraction,
        "resampling_ess_fraction": RESAMPLING_ESS_FRACTION,
        "selected_beta": selected_beta,
        "selected_temperature": selected_temperature,
        "profile": "paper" if config.paper_scale else "pilot",
        "active_profile_config": asdict(config),
        "declared_config_constants": _declared_config_constants(),
        "config_fingerprint": _config_fingerprint(config),
    }


def load_target_spec(output_dir: PathLike) -> dict[str, Any]:
    """Load and minimally validate target_spec.json."""
    path = Path(output_dir) / "target_spec.json"
    with path.open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    required = {"n_particles", "R_WALL", "K_WALL", "zcom_rule"}
    missing = required - result.keys()
    if missing:
        raise ValueError(f"target_spec.json is missing keys: {sorted(missing)}")
    if int(result["n_particles"]) != N_ATOMS:
        raise ValueError("target_spec.json describes a different particle count")
    return result


def load_basin_classifier(output_dir: PathLike) -> dict[str, Any]:
    """Load and validate the fitted basin-classifier bundle."""
    path = Path(output_dir) / "basin_classifier.joblib"
    model = joblib.load(path)
    required = {
        "scaler",
        "pca",
        "kmeans",
        "cluster_to_physical",
        "feature_names",
    }
    if not isinstance(model, dict) or not required.issubset(model):
        raise ValueError("basin_classifier.joblib has an invalid schema")
    return model


def classify_positions(
    x: np.ndarray | Tensor,
    output_dir: PathLike,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quench and classify external positions with the saved model."""
    model = load_basin_classifier(output_dir)
    selected_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tensor = (
        x.detach().to(device=selected_device, dtype=torch.float64)
        if isinstance(x, torch.Tensor)
        else torch.tensor(np.asarray(x), device=selected_device, dtype=torch.float64)
    )
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    _validate_positions(tensor)
    tensor = project_zcom(tensor)
    quenched = batched_fire_quench(tensor)
    descriptors, _ = compute_structural_descriptors(
        quenched.coordinates, quenched.energies, quenched.converged
    )
    labels = _classifier_predict(descriptors, model)
    return (
        labels,
        quenched.energies.detach().cpu().numpy().astype(np.float64),
        descriptors,
        quenched.converged.detach().cpu().numpy().astype(bool),
    )


def _run_to_payload(run: RunState) -> dict[str, Any]:
    return {
        "coordinates": run.coordinates.detach().cpu(),
        "energies": run.energies.detach().cpu(),
        "ancestry_ids": run.ancestry_ids.detach().cpu(),
        "seed_family_ids": run.seed_family_ids.detach().cpu(),
        "log_particle_weights": run.log_particle_weights.detach().cpu(),
        "log_normalization_ratio": run.log_normalization_ratio,
        "numpy_rng_state": run.rng.bit_generator.state,
        "torch_rng_state": run.torch_generator.get_state().cpu(),
        "last_acceptance": run.last_acceptance,
        "last_ess": run.last_ess,
    }


def _restore_torch_generator(
    device: torch.device, state: Tensor, *, context: str
) -> torch.Generator:
    if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8:
        raise ValueError(f"{context} has an invalid PyTorch RNG state")
    generator = torch.Generator(device=device)
    try:
        generator.set_state(state.cpu())
    except RuntimeError:
        digest = hashlib.sha256(state.cpu().numpy().tobytes()).digest()
        fallback_seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
        generator.manual_seed(fallback_seed)
        warnings.warn(
            f"{context} RNG state is not portable to {device}; resumed with "
            "a deterministic seed derived from the saved state. The resumed "
            "trajectory is valid but not bitwise identical.",
            RuntimeWarning,
        )
    return generator


def _payload_to_run(
    payload: Mapping[str, Any],
    *,
    config: Config,
    device: torch.device,
) -> RunState:
    coordinate_source = payload["coordinates"]
    energy_source = payload["energies"]
    ancestry_source = payload["ancestry_ids"]
    family_source = payload["seed_family_ids"]
    log_weight_source = payload["log_particle_weights"]
    if not all(
        isinstance(value, torch.Tensor)
        for value in (
            coordinate_source,
            energy_source,
            ancestry_source,
            family_source,
            log_weight_source,
        )
    ):
        raise ValueError("checkpoint run arrays must be torch tensors")
    if tuple(coordinate_source.shape) != (config.population, N_ATOMS, 3):
        raise ValueError("checkpoint coordinate shape is incompatible")
    if tuple(energy_source.shape) != (config.population,):
        raise ValueError("checkpoint energy shape is incompatible")
    if tuple(ancestry_source.shape) != (config.population,):
        raise ValueError("checkpoint ancestry shape is incompatible")
    if tuple(family_source.shape) != (config.population,):
        raise ValueError("checkpoint family shape is incompatible")
    if tuple(log_weight_source.shape) != (config.population,):
        raise ValueError("checkpoint particle-weight shape is incompatible")
    coordinates = coordinate_source.to(device=device, dtype=torch.float64)
    energies = energy_source.to(device=device, dtype=torch.float64)
    ancestry = ancestry_source.to(device=device, dtype=torch.int64)
    family = family_source.to(device=device, dtype=torch.int8)
    log_particle_weights = log_weight_source.to(
        device=device, dtype=torch.float64
    )
    if not bool(torch.isfinite(coordinates).all()) or not bool(
        torch.isfinite(energies).all()
    ) or not bool(torch.isfinite(log_particle_weights).all()):
        raise ValueError("checkpoint run arrays contain NaN or Inf")
    log_particle_weights = _normalized_log_weights(log_particle_weights)
    if not bool(((family >= 0) & (family <= 2)).all()):
        raise ValueError("checkpoint seed-family IDs are invalid")
    recomputed, _ = total_energy_and_grad(coordinates)
    if not bool(torch.isfinite(recomputed).all()):
        raise ValueError("checkpoint contains invalid coordinates")
    if not torch.allclose(recomputed, energies, rtol=1.0e-9, atol=1.0e-9):
        raise ValueError("checkpoint energies do not match coordinates")
    rng = np.random.default_rng()
    rng.bit_generator.state = payload["numpy_rng_state"]
    generator = _restore_torch_generator(
        device, payload["torch_rng_state"], context="population checkpoint"
    )
    return RunState(
        coordinates=coordinates,
        energies=recomputed,
        ancestry_ids=ancestry,
        seed_family_ids=family,
        log_particle_weights=log_particle_weights,
        log_normalization_ratio=float(payload["log_normalization_ratio"]),
        rng=rng,
        torch_generator=generator,
        last_acceptance=float(payload.get("last_acceptance", math.nan)),
        last_ess=float(payload.get("last_ess", math.nan)),
    )


def _checkpoint_paths(output_dir: Path) -> tuple[Path, Path]:
    return (
        output_dir / "checkpoint_current.pt",
        output_dir / "checkpoint_previous.pt",
    )


def _save_checkpoint(
    output_dir: Path,
    *,
    config: Config,
    stage_index: int,
    beta: float,
    step_size: float,
    runs: Sequence[RunState],
    auxiliary_coordinates: Tensor,
    auxiliary_energies: Tensor,
    auxiliary_generator: torch.Generator,
    history: Sequence[Mapping[str, Any]],
) -> None:
    current, previous = _checkpoint_paths(output_dir)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "config_fingerprint": _config_fingerprint(config),
        "config": asdict(config),
        "completed_stage_index": int(stage_index),
        "current_beta": float(beta),
        "mala_step_size": float(step_size),
        "runs": [_run_to_payload(run) for run in runs],
        "auxiliary_coordinates": auxiliary_coordinates.detach().cpu(),
        "auxiliary_energies": auxiliary_energies.detach().cpu(),
        "auxiliary_torch_rng_state": auxiliary_generator.get_state().cpu(),
        "global_numpy_rng_state": np.random.get_state(),
        "global_torch_rng_state": torch.get_rng_state().cpu(),
        "cuda_rng_states": (
            [state.cpu() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
        "history": list(history),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".checkpoint.", suffix=".pt", dir=output_dir
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if current.exists():
            os.replace(current, previous)
        os.replace(temporary, current)
        _fsync_directory(output_dir)
    finally:
        if temporary.exists():
            temporary.unlink()


def _torch_load_checkpoint(path: Path) -> Mapping[str, Any]:
    with path.open("rb") as handle:
        try:
            return torch.load(handle, map_location="cpu", weights_only=False)
        except TypeError:
            handle.seek(0)
            return torch.load(handle, map_location="cpu")


def _load_checkpoint(
    output_dir: Path,
    *,
    config: Config,
    device: torch.device,
) -> tuple[int, float, float, list[RunState], Tensor, Tensor, torch.Generator, list[dict[str, Any]]] | None:
    current, previous = _checkpoint_paths(output_dir)
    errors: list[str] = []
    for path in (current, previous):
        if not path.exists():
            continue
        try:
            payload = _torch_load_checkpoint(path)
            if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
                raise ValueError("unsupported checkpoint format")
            if payload.get("config_fingerprint") != _config_fingerprint(config):
                raise ValueError(
                    "configuration differs from the checkpoint; delete the "
                    "output directory to restart from scratch"
                )
            run_payloads = payload["runs"]
            if len(run_payloads) != config.independent_runs:
                raise ValueError("checkpoint run count is incompatible")
            runs = [
                _payload_to_run(item, config=config, device=device)
                for item in run_payloads
            ]
            auxiliary_coordinate_source = payload["auxiliary_coordinates"]
            auxiliary_energy_source = payload["auxiliary_energies"]
            if not isinstance(
                auxiliary_coordinate_source, torch.Tensor
            ) or not isinstance(auxiliary_energy_source, torch.Tensor):
                raise ValueError("checkpoint auxiliary arrays must be tensors")
            auxiliary_coordinates = auxiliary_coordinate_source.to(
                device=device, dtype=torch.float64
            )
            auxiliary_energies = auxiliary_energy_source.to(
                device=device, dtype=torch.float64
            )
            if auxiliary_coordinates.shape != (
                AUXILIARY_TUNER_POPULATION,
                N_ATOMS,
                3,
            ):
                raise ValueError("checkpoint auxiliary population shape is invalid")
            if auxiliary_energies.shape != (AUXILIARY_TUNER_POPULATION,):
                raise ValueError("checkpoint auxiliary energy shape is invalid")
            if not bool(torch.isfinite(auxiliary_coordinates).all()) or not bool(
                torch.isfinite(auxiliary_energies).all()
            ):
                raise ValueError("checkpoint auxiliary arrays contain NaN or Inf")
            recomputed, _ = total_energy_and_grad(auxiliary_coordinates)
            if not torch.allclose(
                recomputed, auxiliary_energies, rtol=1.0e-9, atol=1.0e-9
            ):
                raise ValueError("checkpoint auxiliary energies are inconsistent")
            auxiliary_generator = _restore_torch_generator(
                device,
                payload["auxiliary_torch_rng_state"],
                context="auxiliary checkpoint",
            )
            if "global_numpy_rng_state" in payload:
                np.random.set_state(payload["global_numpy_rng_state"])
            if "global_torch_rng_state" in payload:
                torch.set_rng_state(payload["global_torch_rng_state"].cpu())
            cuda_states = payload.get("cuda_rng_states", [])
            if torch.cuda.is_available() and cuda_states:
                try:
                    torch.cuda.set_rng_state_all(
                        [state.cpu() for state in cuda_states]
                    )
                except RuntimeError as exc:
                    warnings.warn(
                        "global CUDA RNG state could not be restored on this "
                        f"GPU layout ({exc}); explicit per-run RNG states were "
                        "restored and remain reproducible.",
                        RuntimeWarning,
                    )
            return (
                int(payload["completed_stage_index"]),
                float(payload["current_beta"]),
                float(payload["mala_step_size"]),
                runs,
                auxiliary_coordinates,
                recomputed,
                auxiliary_generator,
                [dict(item) for item in payload.get("history", [])],
            )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{path.name}: {exc}")
    if errors:
        raise RuntimeError(
            "No valid checkpoint could be loaded. " + " | ".join(errors)
        )
    return None


def _atomic_torch(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _prepare_seeds(
    output_dir: Path,
    config: Config,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
    path = output_dir / "seed_structures.pt"
    if path.exists():
        payload = _torch_load_checkpoint(path)
        if payload.get("config_fingerprint") != _config_fingerprint(config):
            raise RuntimeError(
                "seed cache configuration differs; delete the output directory"
            )
        fcc = payload["fcc"].to(device=device, dtype=torch.float64)
        ico = payload["icosahedral"].to(device=device, dtype=torch.float64)
        liquid = payload["liquid_pool"].to(device=device, dtype=torch.float64)
        return fcc, ico, liquid, dict(payload["diagnostics"])

    seed_rng = np.random.default_rng(config.seed + 71)
    seed_generator = torch.Generator(device=device)
    seed_generator.manual_seed(config.seed + 72)
    fcc, fcc_diagnostics = _construct_fcc_seed(device)
    ico, ico_diagnostics = _construct_icosahedral_seed(
        fcc, device, seed_rng, paper_scale=config.paper_scale
    )
    liquid, liquid_diagnostics = _make_liquid_seed_pool(
        device, seed_rng, seed_generator
    )
    diagnostics = {
        "fcc": fcc_diagnostics,
        "icosahedral": ico_diagnostics,
        "liquid": liquid_diagnostics,
    }
    _atomic_torch(
        path,
        {
            "config_fingerprint": _config_fingerprint(config),
            "fcc": fcc.detach().cpu(),
            "icosahedral": ico.detach().cpu(),
            "liquid_pool": liquid.detach().cpu(),
            "diagnostics": diagnostics,
        },
    )
    _atomic_json(output_dir / "seed_diagnostics.json", diagnostics)
    return fcc, ico, liquid, diagnostics


def _initialize_annealing_state(
    config: Config,
    device: torch.device,
    fcc_seed: Tensor,
    ico_seed: Tensor,
    liquid_pool: Tensor,
) -> tuple[list[RunState], Tensor, Tensor, torch.Generator, float, list[dict[str, Any]]]:
    auxiliary_rng = np.random.default_rng(config.seed + 800000)
    auxiliary_generator = torch.Generator(device=device)
    auxiliary_generator.manual_seed(config.seed + 800001)
    auxiliary_coordinates, _, _ = _assemble_initial_population(
        fcc_seed,
        ico_seed,
        liquid_pool,
        run_id=config.independent_runs,
        population=AUXILIARY_TUNER_POPULATION,
        rng=auxiliary_rng,
        device=device,
    )
    auxiliary_energies, _ = total_energy_and_grad(auxiliary_coordinates)
    step_size = tune_mala_step_size(
        auxiliary_coordinates,
        config.beta_start,
        INITIAL_MALA_STEP_SIZE,
        config.tuning_steps,
        auxiliary_generator,
    )
    auxiliary_result = mala_propagate(
        auxiliary_coordinates,
        auxiliary_energies,
        config.beta_start,
        step_size,
        config.high_t_burnin_steps,
        auxiliary_generator,
        progress_description="Auxiliary beta=1 burn-in",
    )
    auxiliary_coordinates = auxiliary_result.coordinates
    auxiliary_energies = auxiliary_result.energies

    runs: list[RunState] = []
    initial_acceptance: list[float] = []
    for run_id in range(config.independent_runs):
        rng = np.random.default_rng(config.seed + 1000 + run_id)
        generator = torch.Generator(device=device)
        generator.manual_seed(config.seed + 100000 + run_id)
        coordinates, ancestry, family = _assemble_initial_population(
            fcc_seed,
            ico_seed,
            liquid_pool,
            run_id=run_id,
            population=config.population,
            rng=rng,
            device=device,
        )
        energies, _ = total_energy_and_grad(coordinates)
        result = mala_propagate(
            coordinates,
            energies,
            config.beta_start,
            step_size,
            config.high_t_burnin_steps,
            generator,
            progress_description=f"Run {run_id + 1} beta=1 burn-in",
        )
        initial_acceptance.append(result.acceptance_rate)
        runs.append(
            RunState(
                coordinates=result.coordinates,
                energies=result.energies,
                ancestry_ids=ancestry,
                seed_family_ids=family,
                log_particle_weights=torch.full(
                    (config.population,),
                    -math.log(config.population),
                    dtype=torch.float64,
                    device=device,
                ),
                log_normalization_ratio=0.0,
                rng=rng,
                torch_generator=generator,
                last_acceptance=result.acceptance_rate,
                last_ess=float(config.population),
            )
        )
    history = [
        {
            "stage": 0,
            "beta": config.beta_start,
            "temperature": 1.0 / config.beta_start,
            "step_size": step_size,
            "acceptance_by_run": initial_acceptance,
            "auxiliary_acceptance": auxiliary_result.acceptance_rate,
            "ess_by_run": [float(config.population)] * config.independent_runs,
            "resampled_by_run": [False] * config.independent_runs,
            "log_normalization_by_run": [0.0] * config.independent_runs,
            "snapshot_saved": False,
        }
    ]
    return (
        runs,
        auxiliary_coordinates,
        auxiliary_energies,
        auxiliary_generator,
        step_size,
        history,
    )


def _ancestry_diagnostics(
    ancestry: Tensor,
    log_particle_weights: Tensor | None = None,
) -> tuple[int, float]:
    values = ancestry.detach().cpu().numpy()
    unique, inverse = np.unique(values, return_inverse=True)
    if log_particle_weights is None:
        weights = np.full(values.size, 1.0 / values.size, dtype=np.float64)
    else:
        normalized = _normalized_log_weights(log_particle_weights)
        weights = normalized.exp().detach().cpu().numpy()
    masses = np.zeros(unique.size, dtype=np.float64)
    np.add.at(masses, inverse, weights)
    masses /= masses.sum()
    effective = 1.0 / float(np.sum(masses * masses))
    return int(unique.size), effective


def _snapshot_path(output_dir: Path, run_id: int, stage: int) -> Path:
    return (
        output_dir
        / "snapshots"
        / f"snapshot_run{run_id:02d}_stage{stage:06d}.npz"
    )


def _save_population_snapshot(
    output_dir: Path,
    *,
    run_id: int,
    stage: int,
    beta: float,
    step_size: float,
    run: RunState,
    snapshot_seed: int,
) -> Path:
    total_full, _, _ = _energy_components(run.coordinates)
    if not torch.allclose(total_full, run.energies, rtol=1.0e-10, atol=1.0e-10):
        raise RuntimeError("snapshot component energies are inconsistent")
    source_log_weights = _normalized_log_weights(run.log_particle_weights)
    source_ess = effective_sample_size_from_log_weights(source_log_weights)
    snapshot_rng = np.random.default_rng(snapshot_seed)
    parent = systematic_resample(
        source_log_weights.exp().detach().cpu().numpy(),
        snapshot_rng,
    )
    index = torch.tensor(
        parent, dtype=torch.long, device=run.coordinates.device
    )
    snapshot_coordinates = run.coordinates[index]
    snapshot_ancestry = run.ancestry_ids[index]
    snapshot_family = run.seed_family_ids[index]
    coordinates32 = (
        snapshot_coordinates.detach().cpu().numpy().astype(np.float32)
    )
    coordinates32 -= coordinates32.mean(axis=1, keepdims=True)
    stored_coordinates = torch.tensor(
        coordinates32, dtype=torch.float64, device=run.coordinates.device
    )
    total, bare, wall = _energy_components(stored_coordinates)
    path = _snapshot_path(output_dir, run_id, stage)
    _atomic_npz(
        path,
        x=coordinates32,
        U_total=total.detach().cpu().numpy().astype(np.float64),
        U_LJ=bare.detach().cpu().numpy().astype(np.float64),
        U_wall=wall.detach().cpu().numpy().astype(np.float64),
        beta=np.asarray(beta, dtype=np.float64),
        temperature=np.asarray(1.0 / beta, dtype=np.float64),
        ancestry_id=snapshot_ancestry.detach().cpu().numpy().astype(np.int64),
        seed_family_id=snapshot_family.detach().cpu().numpy().astype(np.int8),
        canonical_sample_weight=np.full(
            coordinates32.shape[0],
            1.0 / coordinates32.shape[0],
            dtype=np.float64,
        ),
        snapshot_parent_index=parent.astype(np.int64),
        source_log_particle_weight=(
            source_log_weights.detach().cpu().numpy().astype(np.float64)
        ),
        source_particle_ess=np.asarray(source_ess, dtype=np.float64),
        mala_acceptance_rate=np.asarray(run.last_acceptance, dtype=np.float64),
        mala_step_size=np.asarray(step_size, dtype=np.float64),
        resampling_ess=np.asarray(run.last_ess, dtype=np.float64),
        relative_log_normalization=np.asarray(
            run.log_normalization_ratio, dtype=np.float64
        ),
        run_id=np.asarray(run_id, dtype=np.int32),
        stage=np.asarray(stage, dtype=np.int64),
    )
    return path


def _save_auxiliary_snapshot(
    output_dir: Path,
    *,
    stage: int,
    beta: float,
    step_size: float,
    coordinates: Tensor,
) -> Path:
    coordinates32 = coordinates.detach().cpu().numpy().astype(np.float32)
    coordinates32 -= coordinates32.mean(axis=1, keepdims=True)
    stored = torch.tensor(
        coordinates32, dtype=torch.float64, device=coordinates.device
    )
    total, _, _ = _energy_components(stored)
    path = output_dir / "snapshots" / f"auxiliary_stage{stage:06d}.npz"
    _atomic_npz(
        path,
        x=coordinates32,
        U_total=total.detach().cpu().numpy().astype(np.float64),
        beta=np.asarray(beta, dtype=np.float64),
        temperature=np.asarray(1.0 / beta, dtype=np.float64),
        mala_step_size=np.asarray(step_size, dtype=np.float64),
        stage=np.asarray(stage, dtype=np.int64),
    )
    return path


def _reweight_and_maybe_resample_run(
    run: RunState,
    *,
    current_beta: float,
    next_beta: float,
) -> bool:
    increment = -(next_beta - current_beta) * run.energies
    unnormalized = run.log_particle_weights + increment
    log_normalization_increment = torch.logsumexp(unnormalized, dim=0)
    run.log_normalization_ratio += float(log_normalization_increment.item())
    run.log_particle_weights = unnormalized - log_normalization_increment
    run.last_ess = effective_sample_size_from_log_weights(
        run.log_particle_weights
    )
    threshold = RESAMPLING_ESS_FRACTION * run.coordinates.shape[0]
    if run.last_ess >= threshold:
        return False
    weights = run.log_particle_weights.exp().detach().cpu().numpy()
    parent = systematic_resample(weights, run.rng)
    index = torch.tensor(parent, dtype=torch.long, device=run.coordinates.device)
    run.coordinates = run.coordinates[index].clone()
    run.energies = run.energies[index].clone()
    run.ancestry_ids = run.ancestry_ids[index].clone()
    run.seed_family_ids = run.seed_family_ids[index].clone()
    run.log_particle_weights = torch.full_like(
        run.log_particle_weights,
        -math.log(run.log_particle_weights.numel()),
    )
    return True


def _resample_auxiliary(
    coordinates: Tensor,
    energies: Tensor,
    *,
    current_beta: float,
    next_beta: float,
    stage: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    log_weights = -(next_beta - current_beta) * energies
    weights = _normalized_weights_from_log(log_weights)
    rng = np.random.default_rng(seed + 900000 + stage)
    parent = systematic_resample(weights, rng)
    index = torch.tensor(parent, dtype=torch.long, device=coordinates.device)
    return coordinates[index].clone(), energies[index].clone()


def run_population_annealing(
    output_dir: Path,
    config: Config,
    device: torch.device,
    fcc_seed: Tensor,
    ico_seed: Tensor,
    liquid_pool: Tensor,
) -> list[dict[str, Any]]:
    checkpoint = _load_checkpoint(output_dir, config=config, device=device)
    if checkpoint is None:
        (
            runs,
            auxiliary_coordinates,
            auxiliary_energies,
            auxiliary_generator,
            step_size,
            history,
        ) = _initialize_annealing_state(
            config, device, fcc_seed, ico_seed, liquid_pool
        )
        stage = 0
        beta = config.beta_start
        _save_checkpoint(
            output_dir,
            config=config,
            stage_index=stage,
            beta=beta,
            step_size=step_size,
            runs=runs,
            auxiliary_coordinates=auxiliary_coordinates,
            auxiliary_energies=auxiliary_energies,
            auxiliary_generator=auxiliary_generator,
            history=history,
        )
    else:
        (
            stage,
            beta,
            step_size,
            runs,
            auxiliary_coordinates,
            auxiliary_energies,
            auxiliary_generator,
            history,
        ) = checkpoint
        print(f"Resuming population annealing at stage {stage}, beta={beta:.8f}")

    saved_betas = [
        float(row["beta"]) for row in history if bool(row.get("snapshot_saved"))
    ]
    last_saved_beta = max(saved_betas) if saved_betas else -math.inf
    ancestry_warning_emitted = any(
        min(row.get("effective_ancestry_by_run", [math.inf]))
        < max(10.0, MIN_ANCESTRY_FRACTION * config.population)
        for row in history
    )
    while beta < config.beta_end - 1.0e-12:
        candidate_betas = [
            choose_next_beta(
                run.energies,
                beta,
                config.beta_end,
                config.ess_target_fraction,
                run.log_particle_weights,
            )
            for run in runs
        ]
        next_beta = min(candidate_betas)
        next_beta = min(max(next_beta, beta + 1.0e-10), config.beta_end)
        stage += 1

        resampled_by_run = []
        for run in runs:
            resampled_by_run.append(
                _reweight_and_maybe_resample_run(
                    run, current_beta=beta, next_beta=next_beta
                )
            )
        auxiliary_coordinates, auxiliary_energies = _resample_auxiliary(
            auxiliary_coordinates,
            auxiliary_energies,
            current_beta=beta,
            next_beta=next_beta,
            stage=stage,
            seed=config.seed,
        )
        step_size = tune_mala_step_size(
            auxiliary_coordinates,
            next_beta,
            step_size,
            config.tuning_steps,
            auxiliary_generator,
        )
        auxiliary_result = mala_propagate(
            auxiliary_coordinates,
            auxiliary_energies,
            next_beta,
            step_size,
            config.mala_steps_per_temperature,
            auxiliary_generator,
            progress_description=f"Auxiliary beta={next_beta:.4f}",
        )
        auxiliary_coordinates = auxiliary_result.coordinates
        auxiliary_energies = auxiliary_result.energies

        acceptance_by_run: list[float] = []
        unique_ancestry_by_run: list[int] = []
        effective_ancestry_by_run: list[float] = []
        for run_id, run in enumerate(runs):
            result = mala_propagate(
                run.coordinates,
                run.energies,
                next_beta,
                step_size,
                config.mala_steps_per_temperature,
                run.torch_generator,
                progress_description=(
                    f"Run {run_id + 1}/{config.independent_runs} "
                    f"beta={next_beta:.4f}"
                ),
            )
            run.coordinates = result.coordinates
            run.energies = result.energies
            run.last_acceptance = result.acceptance_rate
            acceptance_by_run.append(result.acceptance_rate)
            unique, effective = _ancestry_diagnostics(
                run.ancestry_ids, run.log_particle_weights
            )
            unique_ancestry_by_run.append(unique)
            effective_ancestry_by_run.append(effective)

        temperature = 1.0 / next_beta
        in_snapshot_range = (
            SNAPSHOT_T_MIN - 1.0e-12
            <= temperature
            <= SNAPSHOT_T_MAX + 1.0e-12
        )
        save_snapshot = in_snapshot_range and (
            next_beta - last_saved_beta >= SNAPSHOT_MIN_BETA_SPACING - 1.0e-12
            or abs(next_beta - 1.0 / SNAPSHOT_T_MIN) < 1.0e-10
        )
        snapshot_paths: list[str] = []
        auxiliary_snapshot_path: str | None = None
        if save_snapshot:
            for run_id, run in enumerate(runs):
                snapshot_paths.append(
                    str(
                        _save_population_snapshot(
                            output_dir,
                            run_id=run_id,
                            stage=stage,
                            beta=next_beta,
                            step_size=step_size,
                            run=run,
                            snapshot_seed=(
                                config.seed
                                + 3000000
                                + stage * config.independent_runs
                                + run_id
                            ),
                        )
                    )
                )
            auxiliary_snapshot_path = str(
                _save_auxiliary_snapshot(
                    output_dir,
                    stage=stage,
                    beta=next_beta,
                    step_size=step_size,
                    coordinates=auxiliary_coordinates,
                )
            )
            last_saved_beta = next_beta

        row = {
            "stage": stage,
            "beta": next_beta,
            "temperature": temperature,
            "step_size": step_size,
            "acceptance_by_run": acceptance_by_run,
            "auxiliary_acceptance": auxiliary_result.acceptance_rate,
            "ess_by_run": [run.last_ess for run in runs],
            "resampled_by_run": resampled_by_run,
            "log_normalization_by_run": [
                run.log_normalization_ratio for run in runs
            ],
            "unique_ancestry_by_run": unique_ancestry_by_run,
            "effective_ancestry_by_run": effective_ancestry_by_run,
            "seed_family_counts_by_run": [
                np.bincount(
                    run.seed_family_ids.detach().cpu().numpy(),
                    minlength=3,
                ).tolist()
                for run in runs
            ],
            "seed_family_weight_by_run": [
                np.bincount(
                    run.seed_family_ids.detach().cpu().numpy(),
                    weights=(
                        _normalized_log_weights(run.log_particle_weights)
                        .exp()
                        .detach()
                        .cpu()
                        .numpy()
                    ),
                    minlength=3,
                ).tolist()
                for run in runs
            ],
            "snapshot_saved": save_snapshot,
            "snapshot_paths": snapshot_paths,
            "auxiliary_snapshot_path": auxiliary_snapshot_path,
        }
        history.append(row)
        beta = next_beta
        _save_checkpoint(
            output_dir,
            config=config,
            stage_index=stage,
            beta=beta,
            step_size=step_size,
            runs=runs,
            auxiliary_coordinates=auxiliary_coordinates,
            auxiliary_energies=auxiliary_energies,
            auxiliary_generator=auxiliary_generator,
            history=history,
        )
        mean_acceptance = float(np.mean(acceptance_by_run))
        print(
            f"Stage {stage}: beta={beta:.6f}, T={1.0 / beta:.6f}, "
            f"h={step_size:.4g}, acceptance={mean_acceptance:.3f}, "
            f"resampled={sum(resampled_by_run)}/{config.independent_runs}, "
            f"min ancestry={min(effective_ancestry_by_run):.1f}"
        )
        ancestry_threshold = max(
            10.0, MIN_ANCESTRY_FRACTION * config.population
        )
        if (
            not ancestry_warning_emitted
            and min(effective_ancestry_by_run) < ancestry_threshold
        ):
            ancestry_warning_emitted = True
            warnings.warn(
                "effective ancestry dropped below the validation threshold; "
                "lost lineages cannot be restored by final thinning. Resume "
                "diagnostics if desired, then restart with PAPER_SCALE=True "
                "or a larger population for an authoritative run.",
                RuntimeWarning,
            )
        if mean_acceptance < ACCEPTANCE_LOW or mean_acceptance > ACCEPTANCE_HIGH:
            warnings.warn(
                f"production MALA acceptance {mean_acceptance:.3f} is outside "
                f"[{ACCEPTANCE_LOW}, {ACCEPTANCE_HIGH}]",
                RuntimeWarning,
            )
    return history


def _analysis_cache_path(output_dir: Path, run_id: int, stage: int) -> Path:
    return (
        output_dir
        / "analysis_cache"
        / f"quench_run{run_id:02d}_stage{stage:06d}.npz"
    )


def _analyze_snapshot_subset(
    snapshot_path: Path,
    cache_path: Path,
    *,
    config: Config,
    device: torch.device,
    run_id: int,
    stage: int,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            if str(data["config_fingerprint"].item()) != _config_fingerprint(config):
                raise RuntimeError(
                    f"analysis cache {cache_path.name} has a different configuration"
                )
            return {key: data[key] for key in data.files}
    with np.load(snapshot_path, allow_pickle=False) as snapshot:
        coordinates = snapshot["x"]
        count = min(config.classify_samples_per_snapshot, coordinates.shape[0])
        rng = np.random.default_rng(config.seed + stage * 1000 + run_id)
        indices = np.sort(rng.choice(coordinates.shape[0], size=count, replace=False))
        selected = coordinates[indices].astype(np.float64)
        total_energy = snapshot["U_total"][indices].astype(np.float64)
        bare_energy = snapshot["U_LJ"][indices].astype(np.float64)
        wall_energy = snapshot["U_wall"][indices].astype(np.float64)
    tensor = torch.tensor(selected, dtype=torch.float64, device=device)
    result = batched_fire_quench(tensor)
    descriptors, no_neighbors = compute_structural_descriptors(
        result.coordinates, result.energies, result.converged
    )
    payload: dict[str, Any] = {
        "config_fingerprint": np.asarray(_config_fingerprint(config)),
        "sample_index": indices.astype(np.int64),
        "original_x": selected.astype(np.float32),
        "original_U_total": total_energy,
        "original_U_LJ": bare_energy,
        "original_U_wall": wall_energy,
        "quenched_x": result.coordinates.detach().cpu().numpy().astype(np.float32),
        "inherent_energy": result.energies.detach().cpu().numpy().astype(np.float64),
        "final_max_force": result.max_forces.detach().cpu().numpy().astype(np.float64),
        "converged": result.converged.detach().cpu().numpy().astype(bool),
        "collision_detected": (
            result.collision_detected.detach().cpu().numpy().astype(bool)
        ),
        "nonfinite_detected": (
            result.nonfinite_detected.detach().cpu().numpy().astype(bool)
        ),
        "fire_iterations": (
            result.iterations.detach().cpu().numpy().astype(np.int64)
        ),
        "fire_retry_attempted": (
            result.retry_attempted.detach().cpu().numpy().astype(bool)
        ),
        "descriptors": descriptors,
        "atoms_without_neighbors": no_neighbors,
    }
    _atomic_npz(cache_path, **payload)
    return {key: np.asarray(value) for key, value in payload.items()}


def _seed_descriptor(seed: Tensor) -> np.ndarray:
    result = batched_fire_quench(
        seed.unsqueeze(0),
        tolerance=FIRE_FORCE_TOLERANCE,
        maximum_iterations=FIRE_SEED_MAX_ITERATIONS,
    )
    if not bool(result.converged[0]):
        raise RuntimeError("a saved structural seed no longer passes FIRE convergence")
    descriptors, _ = compute_structural_descriptors(
        result.coordinates, result.energies, result.converged
    )
    if not np.isfinite(descriptors[0]).all():
        raise RuntimeError("structural seed descriptor is nonfinite")
    return descriptors[0]


def _snapshot_rows(history: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in history
        if bool(row.get("snapshot_saved", False))
    ]


def analyze_snapshots_and_select_temperature(
    output_dir: Path,
    config: Config,
    device: torch.device,
    history: Sequence[Mapping[str, Any]],
    fcc_seed: Tensor,
    ico_seed: Tensor,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], dict[tuple[int, int], dict[str, np.ndarray]]]:
    rows = _snapshot_rows(history)
    if not rows:
        raise RuntimeError(
            "population annealing produced no snapshots in the required "
            "0.10 <= T <= 0.23 range"
        )
    analyses: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    pooled_descriptors: list[np.ndarray] = []
    for row in rows:
        stage = int(row["stage"])
        paths = [Path(item) for item in row["snapshot_paths"]]
        if len(paths) != config.independent_runs:
            raise RuntimeError(f"stage {stage} has an incomplete snapshot set")
        for run_id, snapshot_path in enumerate(paths):
            if not snapshot_path.exists():
                raise FileNotFoundError(snapshot_path)
            analysis = _analyze_snapshot_subset(
                snapshot_path,
                _analysis_cache_path(output_dir, run_id, stage),
                config=config,
                device=device,
                run_id=run_id,
                stage=stage,
            )
            analyses[(stage, run_id)] = analysis
            pooled_descriptors.append(analysis["descriptors"])

    all_descriptors = np.concatenate(pooled_descriptors, axis=0)
    fcc_descriptor = _seed_descriptor(fcc_seed)
    ico_descriptor = _seed_descriptor(ico_seed)
    model, classifier_diagnostics = fit_basin_classifier(
        all_descriptors,
        fcc_descriptor,
        ico_descriptor,
        random_state=config.seed,
    )
    _atomic_joblib(output_dir / "basin_classifier.joblib", model)
    _atomic_json(
        output_dir / "classifier_diagnostics.json", classifier_diagnostics
    )

    scan_rows: list[dict[str, Any]] = []
    representative: dict[int, tuple[float, np.ndarray]] = {}
    for row in rows:
        stage = int(row["stage"])
        per_run_fractions: list[np.ndarray] = []
        per_run_classification_failure: list[float] = []
        per_run_quench_failure: list[float] = []
        per_run_descriptor_invalid: list[float] = []
        per_run_collision_failure: list[float] = []
        per_run_nonfinite_failure: list[float] = []
        per_run_iteration_failure: list[float] = []
        per_run_retry_rate: list[float] = []
        per_run_counts: list[list[int]] = []
        for run_id in range(config.independent_runs):
            analysis = analyses[(stage, run_id)]
            labels = _classifier_predict(analysis["descriptors"], model)
            analysis["labels"] = labels
            converged = np.asarray(analysis["converged"], dtype=bool)
            successful = converged & (labels >= 0)
            failed_quench = ~converged
            collision_failure = failed_quench & np.asarray(
                analysis["collision_detected"], dtype=bool
            )
            nonfinite_failure = failed_quench & np.asarray(
                analysis["nonfinite_detected"], dtype=bool
            )
            iteration_failure = (
                failed_quench & ~collision_failure & ~nonfinite_failure
            )
            descriptor_invalid = converged & (labels < 0)
            per_run_classification_failure.append(
                1.0 - float(np.mean(successful))
            )
            per_run_quench_failure.append(float(np.mean(failed_quench)))
            per_run_descriptor_invalid.append(
                float(np.mean(descriptor_invalid))
            )
            per_run_collision_failure.append(
                float(np.mean(collision_failure))
            )
            per_run_nonfinite_failure.append(
                float(np.mean(nonfinite_failure))
            )
            per_run_iteration_failure.append(
                float(np.mean(iteration_failure))
            )
            per_run_retry_rate.append(
                float(np.mean(analysis["fire_retry_attempted"]))
            )
            counts = np.bincount(labels[successful], minlength=3)[:3]
            per_run_counts.append(counts.astype(int).tolist())
            if counts.sum() == 0:
                fractions = np.full(3, np.nan, dtype=np.float64)
            else:
                fractions = counts.astype(np.float64) / counts.sum()
            per_run_fractions.append(fractions)
            for physical in (FCC, ICOSAHEDRAL, LIQUID):
                candidates = np.where(successful & (labels == physical))[0]
                if candidates.size == 0:
                    continue
                local = candidates[
                    np.argmin(analysis["inherent_energy"][candidates])
                ]
                energy = float(analysis["inherent_energy"][local])
                if physical not in representative or energy < representative[physical][0]:
                    representative[physical] = (
                        energy,
                        np.asarray(analysis["quenched_x"][local], dtype=np.float64),
                    )

        fraction_array = np.asarray(per_run_fractions, dtype=np.float64)
        mean_fraction = np.nanmean(fraction_array, axis=0)
        finite_run_count = np.sum(np.isfinite(fraction_array), axis=0)
        standard_error = np.full(3, np.inf, dtype=np.float64)
        for physical in range(3):
            if finite_run_count[physical] >= 2:
                standard_error[physical] = float(
                    np.nanstd(
                        fraction_array[:, physical], ddof=1
                    )
                    / math.sqrt(int(finite_run_count[physical]))
                )
        log_z = np.asarray(row["log_normalization_by_run"], dtype=np.float64)
        ess = np.asarray(row["ess_by_run"], dtype=np.float64)
        acceptance = np.asarray(row["acceptance_by_run"], dtype=np.float64)
        unique_ancestry = np.asarray(
            row["unique_ancestry_by_run"], dtype=np.float64
        )
        effective_ancestry = np.asarray(
            row["effective_ancestry_by_run"], dtype=np.float64
        )
        scan_rows.append(
            {
                "stage": stage,
                "beta": float(row["beta"]),
                "T": float(row["temperature"]),
                "FCC_fraction": float(mean_fraction[FCC]),
                "ICO_fraction": float(mean_fraction[ICOSAHEDRAL]),
                "liquid_fraction": float(mean_fraction[LIQUID]),
                "FCC_standard_error": float(standard_error[FCC]),
                "ICO_standard_error": float(standard_error[ICOSAHEDRAL]),
                "liquid_standard_error": float(standard_error[LIQUID]),
                "unclassified_fraction": float(
                    np.mean(per_run_classification_failure)
                ),
                "classification_failure_rate": float(
                    np.mean(per_run_classification_failure)
                ),
                "quench_failure_rate": float(
                    np.mean(per_run_quench_failure)
                ),
                "descriptor_invalid_rate": float(
                    np.mean(per_run_descriptor_invalid)
                ),
                "collision_failure_rate": float(
                    np.mean(per_run_collision_failure)
                ),
                "nonfinite_failure_rate": float(
                    np.mean(per_run_nonfinite_failure)
                ),
                "iteration_limit_failure_rate": float(
                    np.mean(per_run_iteration_failure)
                ),
                "FIRE_retry_rate": float(np.mean(per_run_retry_rate)),
                "ESS": float(np.mean(ess)),
                "ESS_min": float(np.min(ess)),
                "MALA_step_size": float(row["step_size"]),
                "MALA_acceptance": float(np.mean(acceptance)),
                "MALA_acceptance_min": float(np.min(acceptance)),
                "MALA_acceptance_max": float(np.max(acceptance)),
                "relative_log_normalization": float(np.mean(log_z)),
                "relative_log_normalization_standard_error": (
                    float(np.std(log_z, ddof=1) / math.sqrt(log_z.size))
                    if log_z.size > 1
                    else 0.0
                ),
                "unique_ancestry_mean": float(np.mean(unique_ancestry)),
                "unique_ancestry_min": int(np.min(unique_ancestry)),
                "effective_ancestry_mean": float(np.mean(effective_ancestry)),
                "effective_ancestry_min": float(np.min(effective_ancestry)),
                "resampled_run_count": int(
                    np.sum(np.asarray(row["resampled_by_run"], dtype=bool))
                ),
                "all_runs_both_solids": bool(
                    all(
                        counts[FCC] > 0 and counts[ICOSAHEDRAL] > 0
                        for counts in per_run_counts
                    )
                ),
                "finite_run_count_min": int(np.min(finite_run_count)),
                "_per_run_fractions": fraction_array,
                "_per_run_counts": per_run_counts,
            }
        )

    public_scan_rows = [
        {key: value for key, value in row.items() if not key.startswith("_")}
        for row in scan_rows
    ]
    scan_frame = pd.DataFrame(public_scan_rows).sort_values("beta")
    _atomic_dataframe(output_dir / "temperature_scan.csv", scan_frame)

    candidates: list[dict[str, Any]] = []
    for row in scan_rows:
        p_fcc = float(row["FCC_fraction"])
        p_ico = float(row["ICO_fraction"])
        p_liquid = float(row["liquid_fraction"])
        finite_fractions = all(
            math.isfinite(value) for value in (p_fcc, p_ico, p_liquid)
        )
        basin_constraints_satisfied = (
            finite_fractions
            and p_fcc >= 0.05
            and p_ico >= 0.05
            and p_liquid <= 0.10
        )
        standard_error_max = max(
            float(row["FCC_standard_error"]),
            float(row["ICO_standard_error"]),
            float(row["liquid_standard_error"]),
        )
        ancestry_threshold = max(
            10.0, MIN_ANCESTRY_FRACTION * config.population
        )
        diagnostic_reliability_satisfied = bool(
            float(row["quench_failure_rate"]) <= QUENCH_FAILURE_MAX
            and float(row["classification_failure_rate"])
            <= QUENCH_FAILURE_MAX
            and standard_error_max <= BASIN_STANDARD_ERROR_MAX
            and bool(row["all_runs_both_solids"])
            and float(row["effective_ancestry_min"]) >= ancestry_threshold
            and int(row["finite_run_count_min"]) == config.independent_runs
        )
        eligible = (
            basin_constraints_satisfied
            and diagnostic_reliability_satisfied
        )
        score = (
            abs(
                math.log(
                    (p_fcc + SELECTION_EPSILON)
                    / (p_ico + SELECTION_EPSILON)
                )
            )
            + 5.0 * p_liquid
            if finite_fractions
            else math.inf
        )
        candidate = {
            key: _json_ready(value)
            for key, value in row.items()
            if not key.startswith("_")
        }
        candidate["basin_constraints_satisfied"] = (
            basin_constraints_satisfied
        )
        candidate["diagnostic_reliability_satisfied"] = (
            diagnostic_reliability_satisfied
        )
        candidate["eligible"] = eligible
        candidate["selection_score"] = score
        candidates.append(candidate)
    eligible_candidates = [item for item in candidates if item["eligible"]]
    basin_candidates = [
        item for item in candidates if item["basin_constraints_satisfied"]
    ]
    finite_candidates = [
        item for item in candidates if math.isfinite(float(item["selection_score"]))
    ]
    if not finite_candidates:
        raise RuntimeError(
            "no snapshot temperature yielded finite classified basin fractions"
        )
    selection_constraints_satisfied = bool(eligible_candidates)
    selected = min(
        (
            eligible_candidates
            if eligible_candidates
            else basin_candidates if basin_candidates else finite_candidates
        ),
        key=lambda item: float(item["selection_score"]),
    )
    selected_stage = int(selected["stage"])
    selected_row = next(
        row for row in scan_rows if int(row["stage"]) == selected_stage
    )
    selected_payload = {
        "selected_temperature": float(selected["T"]),
        "selected_beta": float(selected["beta"]),
        "FCC_fraction": float(selected["FCC_fraction"]),
        "ICO_fraction": float(selected["ICO_fraction"]),
        "liquid_fraction": float(selected["liquid_fraction"]),
        "FCC_standard_error": float(selected["FCC_standard_error"]),
        "ICO_standard_error": float(selected["ICO_standard_error"]),
        "liquid_standard_error": float(selected["liquid_standard_error"]),
        "unclassified_fraction": float(selected["unclassified_fraction"]),
        "selection_score": float(selected["selection_score"]),
        "basin_constraints_satisfied": bool(
            selected["basin_constraints_satisfied"]
        ),
        "diagnostic_reliability_satisfied": bool(
            selected["diagnostic_reliability_satisfied"]
        ),
        "eligibility_constraints_satisfied": selection_constraints_satisfied,
        "selected_quench_failure_rate": float(
            selected["quench_failure_rate"]
        ),
        "selected_classification_failure_rate": float(
            selected["classification_failure_rate"]
        ),
        "selected_effective_ancestry_min": float(
            selected["effective_ancestry_min"]
        ),
        "selected_stage": selected_stage,
        "per_run_fractions": np.asarray(
            selected_row["_per_run_fractions"]
        ).tolist(),
        "per_run_counts": selected_row["_per_run_counts"],
        "all_candidates": candidates,
    }
    _atomic_json(output_dir / "selected_temperature.json", selected_payload)
    temperature = float(selected_payload["selected_temperature"])
    if temperature < 0.12 or temperature > 0.18:
        warnings.warn(
            f"selected temperature {temperature:.5f} lies outside [0.12, 0.18]",
            RuntimeWarning,
        )
    if not bool(selected_payload["basin_constraints_satisfied"]):
        warnings.warn(
            "no saved temperature met the coexistence eligibility constraints",
            RuntimeWarning,
        )
    elif not selection_constraints_satisfied:
        warnings.warn(
            "a coexistence candidate was found, but its quench reliability, "
            "run-to-run uncertainty, per-run basin coverage, or ancestry "
            "diversity was insufficient; it is retained for pilot diagnostics",
            RuntimeWarning,
        )
    representative_fallbacks: list[str] = []
    if FCC not in representative:
        bare, _ = lj_bare_energy_and_grad(fcc_seed.unsqueeze(0))
        representative[FCC] = (
            float(bare[0].item()),
            fcc_seed.detach().cpu().numpy(),
        )
        representative_fallbacks.append("FCC seed")
    if ICOSAHEDRAL not in representative:
        bare, _ = lj_bare_energy_and_grad(ico_seed.unsqueeze(0))
        representative[ICOSAHEDRAL] = (
            float(bare[0].item()),
            ico_seed.detach().cpu().numpy(),
        )
        representative_fallbacks.append("icosahedral seed")
    if LIQUID not in representative:
        fallback_candidates: list[tuple[float, np.ndarray]] = []
        for analysis in analyses.values():
            valid = np.asarray(analysis["converged"], dtype=bool)
            for index in np.where(valid)[0]:
                fallback_candidates.append(
                    (
                        float(analysis["inherent_energy"][index]),
                        np.asarray(analysis["quenched_x"][index], dtype=np.float64),
                    )
                )
        if not fallback_candidates:
            raise RuntimeError("no converged structure exists for a liquid fallback")
        representative[LIQUID] = max(fallback_candidates, key=lambda item: item[0])
        representative_fallbacks.append(
            "highest-energy converged diagnostic structure for LIQUID"
        )
    classifier_diagnostics["representative_fallbacks"] = representative_fallbacks
    _atomic_json(
        output_dir / "classifier_diagnostics.json", classifier_diagnostics
    )
    _write_representative_xyz(
        output_dir / "representative_structures.xyz", representative
    )
    return model, scan_frame, selected_payload, analyses


def _write_representative_xyz(
    path: Path, representatives: Mapping[int, tuple[float, np.ndarray]]
) -> None:
    blocks: list[str] = []
    for physical in (FCC, ICOSAHEDRAL, LIQUID):
        if physical not in representatives:
            continue
        energy, coordinates = representatives[physical]
        blocks.append(str(N_ATOMS))
        blocks.append(
            f"basin={FAMILY_NAMES[physical]} bare_inherent_energy={energy:.12f} "
            "units=reduced_LJ"
        )
        for point in coordinates:
            blocks.append(
                f"Ar {point[0]:.12f} {point[1]:.12f} {point[2]:.12f}"
            )
    _atomic_text(path, "\n".join(blocks) + ("\n" if blocks else ""))


def _final_state_path(output_dir: Path, run_id: int) -> Path:
    return output_dir / "final_state" / f"run{run_id:02d}.pt"


def _final_draw_path(output_dir: Path, run_id: int, draw_id: int) -> Path:
    return (
        output_dir
        / "final_draws"
        / f"run{run_id:02d}_draw{draw_id:03d}.npz"
    )


def _load_selected_history_row(
    history: Sequence[Mapping[str, Any]], selected_stage: int
) -> dict[str, Any]:
    matches = [dict(row) for row in history if int(row["stage"]) == selected_stage]
    if len(matches) != 1 or not bool(matches[0].get("snapshot_saved")):
        raise RuntimeError("selected stage does not identify one complete snapshot")
    return matches[0]


def _importance_resample_snapshot(
    snapshot_path: Path,
    *,
    beta_star: float,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, float, float]:
    with np.load(snapshot_path, allow_pickle=False) as data:
        coordinates = torch.tensor(
            data["x"], dtype=torch.float64, device=device
        )
        ancestry = torch.tensor(
            data["ancestry_id"], dtype=torch.int64, device=device
        )
        family = torch.tensor(
            data["seed_family_id"], dtype=torch.int8, device=device
        )
        beta_snapshot = float(data["beta"])
    coordinates = project_zcom(coordinates)
    energies, _ = total_energy_and_grad(coordinates)
    log_weights = -(beta_star - beta_snapshot) * energies
    ess = effective_sample_size_from_log_weights(log_weights)
    parent = systematic_resample(_normalized_weights_from_log(log_weights), rng)
    index = torch.tensor(parent, dtype=torch.long, device=device)
    return (
        coordinates[index].clone(),
        energies[index].clone(),
        ancestry[index].clone(),
        family[index].clone(),
        ess,
        beta_snapshot,
    )


def _load_final_state(
    path: Path,
    *,
    config: Config,
    beta_star: float,
    device: torch.device,
) -> dict[str, Any]:
    payload = dict(_torch_load_checkpoint(path))
    if payload.get("format_version") != PIPELINE_FORMAT_VERSION:
        raise RuntimeError(f"{path.name} has an unsupported format version")
    if payload.get("config_fingerprint") != _config_fingerprint(config):
        raise RuntimeError(f"{path.name} has a different configuration")
    if not math.isclose(
        float(payload["beta"]), beta_star, rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise RuntimeError(f"{path.name} has a different selected beta")
    sources = [
        payload.get("coordinates"),
        payload.get("energies"),
        payload.get("ancestry_ids"),
        payload.get("seed_family_ids"),
    ]
    if not all(isinstance(value, torch.Tensor) for value in sources):
        raise RuntimeError(f"{path.name} contains non-tensor state arrays")
    if tuple(sources[0].shape) != (config.population, N_ATOMS, 3):
        raise RuntimeError(f"{path.name} has an invalid coordinate shape")
    for source, label in zip(
        sources[1:],
        ("energy", "ancestry", "seed-family"),
    ):
        if tuple(source.shape) != (config.population,):
            raise RuntimeError(f"{path.name} has an invalid {label} shape")
    coordinates = sources[0].to(device=device, dtype=torch.float64)
    energies = sources[1].to(device=device, dtype=torch.float64)
    if not bool(torch.isfinite(coordinates).all()) or not bool(
        torch.isfinite(energies).all()
    ):
        raise RuntimeError(f"{path.name} contains NaN or Inf")
    recomputed, _ = total_energy_and_grad(coordinates)
    if not torch.allclose(recomputed, energies, rtol=1.0e-9, atol=1.0e-9):
        raise RuntimeError(f"{path.name} has inconsistent energies")
    payload["coordinates"] = coordinates
    payload["energies"] = recomputed
    payload["ancestry_ids"] = sources[2].to(
        device=device, dtype=torch.int64
    )
    payload["seed_family_ids"] = sources[3].to(
        device=device, dtype=torch.int8
    )
    if not bool(
        (
            (payload["seed_family_ids"] >= 0)
            & (payload["seed_family_ids"] <= 2)
        ).all()
    ):
        raise RuntimeError(f"{path.name} has invalid seed-family IDs")
    next_draw = int(payload.get("next_draw", -1))
    if not 0 <= next_draw <= config.final_number_of_draws:
        raise RuntimeError(f"{path.name} has an invalid draw cursor")
    generator = _restore_torch_generator(
        device, payload["torch_rng_state"], context=f"{path.name} final state"
    )
    payload["generator"] = generator
    return payload


def _save_final_state(
    path: Path,
    *,
    config: Config,
    beta_star: float,
    coordinates: Tensor,
    energies: Tensor,
    ancestry_ids: Tensor,
    seed_family_ids: Tensor,
    generator: torch.Generator,
    next_draw: int,
    equilibration_acceptance: float,
    draw_acceptances: Sequence[float],
    importance_ess: float,
    beta_snapshot: float,
) -> None:
    _atomic_torch(
        path,
        {
            "format_version": PIPELINE_FORMAT_VERSION,
            "config_fingerprint": _config_fingerprint(config),
            "beta": beta_star,
            "coordinates": coordinates.detach().cpu(),
            "energies": energies.detach().cpu(),
            "ancestry_ids": ancestry_ids.detach().cpu(),
            "seed_family_ids": seed_family_ids.detach().cpu(),
            "torch_rng_state": generator.get_state().cpu(),
            "next_draw": int(next_draw),
            "equilibration_acceptance": float(equilibration_acceptance),
            "draw_acceptances": list(draw_acceptances),
            "importance_ess": float(importance_ess),
            "beta_snapshot": float(beta_snapshot),
        },
    )


def run_final_production(
    output_dir: Path,
    config: Config,
    device: torch.device,
    history: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Any],
) -> tuple[list[Path], dict[str, Any]]:
    beta_star = float(selected["selected_beta"])
    stage = int(selected["selected_stage"])
    row = _load_selected_history_row(history, stage)
    auxiliary_path_value = row.get("auxiliary_snapshot_path")
    if not auxiliary_path_value:
        raise RuntimeError("selected stage lacks its independent auxiliary snapshot")
    with np.load(Path(auxiliary_path_value), allow_pickle=False) as auxiliary_file:
        auxiliary_coordinates = torch.tensor(
            auxiliary_file["x"], dtype=torch.float64, device=device
        )
        initial_h = float(auxiliary_file["mala_step_size"])
    auxiliary_coordinates = project_zcom(auxiliary_coordinates)
    auxiliary_generator = torch.Generator(device=device)
    auxiliary_generator.manual_seed(config.seed + 700000 + stage)
    final_h = tune_mala_step_size(
        auxiliary_coordinates,
        beta_star,
        initial_h,
        config.tuning_steps,
        auxiliary_generator,
    )

    draw_paths: list[Path] = []
    run_metadata: list[dict[str, Any]] = []
    snapshot_paths = [Path(item) for item in row["snapshot_paths"]]
    for run_id, snapshot_path in enumerate(snapshot_paths):
        state_path = _final_state_path(output_dir, run_id)
        if state_path.exists():
            state = _load_final_state(
                state_path,
                config=config,
                beta_star=beta_star,
                device=device,
            )
            coordinates = state["coordinates"]
            energies = state["energies"]
            ancestry = state["ancestry_ids"]
            family = state["seed_family_ids"]
            generator = state["generator"]
            next_draw = int(state["next_draw"])
            equilibration_acceptance = float(state["equilibration_acceptance"])
            draw_acceptances = list(state["draw_acceptances"])
            importance_ess = float(state["importance_ess"])
            beta_snapshot = float(state["beta_snapshot"])
            print(f"Resuming final run {run_id} at draw {next_draw}")
        else:
            rng = np.random.default_rng(config.seed + 600000 + run_id)
            (
                coordinates,
                energies,
                ancestry,
                family,
                importance_ess,
                beta_snapshot,
            ) = _importance_resample_snapshot(
                snapshot_path,
                beta_star=beta_star,
                rng=rng,
                device=device,
            )
            generator = torch.Generator(device=device)
            generator.manual_seed(config.seed + 610000 + run_id)
            equilibrated = mala_propagate(
                coordinates,
                energies,
                beta_star,
                final_h,
                config.final_equilibration_steps,
                generator,
                progress_description=f"Final equilibration run {run_id + 1}",
            )
            coordinates = equilibrated.coordinates
            energies = equilibrated.energies
            equilibration_acceptance = equilibrated.acceptance_rate
            draw_acceptances: list[float] = []
            next_draw = 0
            _save_final_state(
                state_path,
                config=config,
                beta_star=beta_star,
                coordinates=coordinates,
                energies=energies,
                ancestry_ids=ancestry,
                seed_family_ids=family,
                generator=generator,
                next_draw=next_draw,
                equilibration_acceptance=equilibration_acceptance,
                draw_acceptances=draw_acceptances,
                importance_ess=importance_ess,
                beta_snapshot=beta_snapshot,
            )

        for draw_id in range(next_draw, config.final_number_of_draws):
            thinned = mala_propagate(
                coordinates,
                energies,
                beta_star,
                final_h,
                config.final_thinning_steps,
                generator,
                progress_description=(
                    f"Final run {run_id + 1}, draw {draw_id + 1}"
                ),
            )
            coordinates = thinned.coordinates
            energies = thinned.energies
            draw_acceptances.append(thinned.acceptance_rate)
            draw_path = _final_draw_path(output_dir, run_id, draw_id)
            coordinates32 = coordinates.detach().cpu().numpy().astype(np.float32)
            coordinates32 -= coordinates32.mean(axis=1, keepdims=True)
            _atomic_npz(
                draw_path,
                x=coordinates32,
                run_id=np.full(config.population, run_id, dtype=np.int16),
                ancestry_id=ancestry.detach().cpu().numpy().astype(np.int64),
                seed_family_id=family.detach().cpu().numpy().astype(np.int8),
                draw_id=np.full(config.population, draw_id, dtype=np.int16),
                beta=np.asarray(beta_star, dtype=np.float64),
            )
            _save_final_state(
                state_path,
                config=config,
                beta_star=beta_star,
                coordinates=coordinates,
                energies=energies,
                ancestry_ids=ancestry,
                seed_family_ids=family,
                generator=generator,
                next_draw=draw_id + 1,
                equilibration_acceptance=equilibration_acceptance,
                draw_acceptances=draw_acceptances,
                importance_ess=importance_ess,
                beta_snapshot=beta_snapshot,
            )
        for draw_id in range(config.final_number_of_draws):
            path = _final_draw_path(output_dir, run_id, draw_id)
            if not path.exists():
                raise RuntimeError(f"missing final draw artifact {path}")
            draw_paths.append(path)
        run_metadata.append(
            {
                "run_id": run_id,
                "importance_ess": importance_ess,
                "importance_ess_fraction": importance_ess / config.population,
                "beta_snapshot": beta_snapshot,
                "beta_star": beta_star,
                "equilibration_acceptance": equilibration_acceptance,
                "draw_acceptances": draw_acceptances,
            }
        )
    metadata = {
        "mala_step_size": final_h,
        "runs": run_metadata,
        "mean_equilibration_acceptance": float(
            np.mean([item["equilibration_acceptance"] for item in run_metadata])
        ),
        "mean_draw_acceptance": float(
            np.mean(
                [
                    rate
                    for item in run_metadata
                    for rate in item["draw_acceptances"]
                ]
            )
        ),
    }
    _atomic_json(output_dir / "final_production_diagnostics.json", metadata)
    return draw_paths, metadata


def transform_classify_final_samples(
    draw_paths: Sequence[Path],
    model: Mapping[str, Any],
    *,
    beta_star: float,
    config: Config,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[int, tuple[float, np.ndarray]]]:
    total_count = len(draw_paths) * config.population
    output = {
        "x": np.empty((total_count, N_ATOMS, 3), dtype=np.float32),
        "U_total": np.empty(total_count, dtype=np.float64),
        "U_LJ": np.empty(total_count, dtype=np.float64),
        "U_wall": np.empty(total_count, dtype=np.float64),
        "labels": np.full(total_count, UNCLASSIFIED, dtype=np.int8),
        "classification_converged": np.zeros(total_count, dtype=bool),
        "inherent_energy": np.full(total_count, np.nan, dtype=np.float64),
        "run_id": np.empty(total_count, dtype=np.int16),
        "ancestry_id": np.empty(total_count, dtype=np.int64),
        "seed_family_id": np.empty(total_count, dtype=np.int8),
    }
    representatives: dict[int, tuple[float, np.ndarray]] = {}
    maximum_invariance_error = 0.0
    maximum_invariance_relative_error = 0.0
    maximum_zcom_error = 0.0
    final_quench_failures = 0
    final_collision_failures = 0
    final_nonfinite_failures = 0
    final_iteration_failures = 0
    final_retry_attempts = 0
    cursor = 0
    for file_index, path in enumerate(draw_paths):
        with np.load(path, allow_pickle=False) as data:
            raw_x = data["x"].astype(np.float64)
            raw_run = data["run_id"].astype(np.int16)
            raw_ancestry = data["ancestry_id"].astype(np.int64)
            raw_family = data["seed_family_id"].astype(np.int8)
        for start in range(0, raw_x.shape[0], FIRE_CHUNK_SIZE):
            stop = min(start + FIRE_CHUNK_SIZE, raw_x.shape[0])
            count = stop - start
            destination = slice(cursor, cursor + count)
            original = torch.tensor(
                raw_x[start:stop], dtype=torch.float64, device=device
            )
            original = project_zcom(original)
            original_energy, _, _ = _energy_components(original)
            transformed = random_rotate_and_permute(
                original,
                seed=config.seed + 10000000 + file_index * 10000 + start,
            )
            if not isinstance(transformed, torch.Tensor):
                raise AssertionError("tensor transformation changed its container type")
            transformed = project_zcom(transformed.to(dtype=torch.float64))
            transformed_energy, _, _ = _energy_components(transformed)
            absolute_error = torch.abs(transformed_energy - original_energy)
            relative_error = absolute_error / torch.clamp(
                torch.abs(original_energy), min=1.0
            )
            maximum_invariance_error = max(
                maximum_invariance_error, float(absolute_error.max().item())
            )
            maximum_invariance_relative_error = max(
                maximum_invariance_relative_error,
                float(relative_error.max().item()),
            )
            if not torch.allclose(
                transformed_energy,
                original_energy,
                rtol=ENERGY_INVARIANCE_RTOL,
                atol=ENERGY_INVARIANCE_ATOL,
            ):
                raise RuntimeError(
                    "energy changed under final rotation or particle permutation"
                )

            stored_x = transformed.detach().cpu().numpy().astype(np.float32)
            stored_x -= stored_x.mean(axis=1, keepdims=True)
            maximum_zcom_error = max(
                maximum_zcom_error,
                float(np.max(np.abs(stored_x.mean(axis=1)))),
            )
            stored_tensor = torch.tensor(
                stored_x, dtype=torch.float64, device=device
            )
            stored_tensor = project_zcom(stored_tensor)
            total, bare, wall = _energy_components(stored_tensor)
            quenched = batched_fire_quench(stored_tensor)
            descriptors, _ = compute_structural_descriptors(
                quenched.coordinates, quenched.energies, quenched.converged
            )
            labels = _classifier_predict(descriptors, model)
            converged = quenched.converged.detach().cpu().numpy().astype(bool)
            labels[~converged] = UNCLASSIFIED
            failed_quench = ~converged
            collision_failure = failed_quench & (
                quenched.collision_detected.detach().cpu().numpy().astype(bool)
            )
            nonfinite_failure = failed_quench & (
                quenched.nonfinite_detected.detach().cpu().numpy().astype(bool)
            )
            iteration_failure = (
                failed_quench & ~collision_failure & ~nonfinite_failure
            )
            final_quench_failures += int(np.sum(failed_quench))
            final_collision_failures += int(np.sum(collision_failure))
            final_nonfinite_failures += int(np.sum(nonfinite_failure))
            final_iteration_failures += int(np.sum(iteration_failure))
            final_retry_attempts += int(
                quenched.retry_attempted.sum().item()
            )

            output["x"][destination] = stored_x
            output["U_total"][destination] = total.detach().cpu().numpy()
            output["U_LJ"][destination] = bare.detach().cpu().numpy()
            output["U_wall"][destination] = wall.detach().cpu().numpy()
            output["labels"][destination] = labels
            output["classification_converged"][destination] = converged
            output["inherent_energy"][destination] = (
                quenched.energies.detach().cpu().numpy()
            )
            output["run_id"][destination] = raw_run[start:stop]
            output["ancestry_id"][destination] = raw_ancestry[start:stop]
            output["seed_family_id"][destination] = raw_family[start:stop]
            quenched_np = quenched.coordinates.detach().cpu().numpy()
            inherent_np = quenched.energies.detach().cpu().numpy()
            for physical in (FCC, ICOSAHEDRAL, LIQUID):
                candidates = np.where(converged & (labels == physical))[0]
                if candidates.size == 0:
                    continue
                local = int(candidates[np.argmin(inherent_np[candidates])])
                energy = float(inherent_np[local])
                if physical not in representatives or energy < representatives[physical][0]:
                    representatives[physical] = (energy, quenched_np[local])
            cursor += count
    if cursor != total_count:
        raise RuntimeError("final sample collation count is inconsistent")
    output["E_target"] = beta_star * output["U_total"]
    output["x_flat"] = output["x"].reshape(total_count, N_ATOMS * 3)
    output["canonical_sample_weight"] = np.full(
        total_count, 1.0 / total_count, dtype=np.float64
    )
    diagnostics = {
        "sample_count": total_count,
        "maximum_rotation_permutation_energy_error": maximum_invariance_error,
        "maximum_rotation_permutation_relative_error": (
            maximum_invariance_relative_error
        ),
        "maximum_stored_zcom_error": maximum_zcom_error,
        "classification_failure_rate": float(
            np.mean(output["labels"] == UNCLASSIFIED)
        ),
        "quench_failure_rate": final_quench_failures / total_count,
        "collision_failure_rate": final_collision_failures / total_count,
        "nonfinite_failure_rate": final_nonfinite_failures / total_count,
        "iteration_limit_failure_rate": (
            final_iteration_failures / total_count
        ),
        "FIRE_retry_rate": final_retry_attempts / total_count,
    }
    return output, diagnostics, representatives


def _fraction_and_standard_error(
    labels: np.ndarray, run_ids: np.ndarray, run_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fractions = np.zeros((run_count, 3), dtype=np.float64)
    for run_id in range(run_count):
        selected = labels[run_ids == run_id]
        selected = selected[selected >= 0]
        counts = np.bincount(selected, minlength=3)[:3]
        fractions[run_id] = (
            counts / counts.sum() if counts.sum() else np.full(3, np.nan)
        )
    mean = np.nanmean(fractions, axis=0)
    standard_error = np.full(3, np.inf, dtype=np.float64)
    finite_run_count = np.sum(np.isfinite(fractions), axis=0)
    for physical in range(3):
        if finite_run_count[physical] >= 2:
            standard_error[physical] = float(
                np.nanstd(fractions[:, physical], ddof=1)
                / math.sqrt(int(finite_run_count[physical]))
            )
    return mean, standard_error, fractions


def build_quality_report(
    *,
    config: Config,
    self_tests: Mapping[str, Any],
    seed_diagnostics: Mapping[str, Any],
    classifier_diagnostics: Mapping[str, Any],
    selected: Mapping[str, Any],
    scan: pd.DataFrame,
    history: Sequence[Mapping[str, Any]],
    final_data: Mapping[str, np.ndarray],
    final_diagnostics: Mapping[str, Any],
    final_production_diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    labels = final_data["labels"]
    run_ids = final_data["run_id"]
    final_fraction, final_se, per_run_fraction = _fraction_and_standard_error(
        labels, run_ids, config.independent_runs
    )
    classified = labels >= 0
    finite_samples = (
        np.isfinite(final_data["x"]).all()
        and np.isfinite(final_data["U_total"]).all()
        and np.isfinite(final_data["U_LJ"]).all()
        and np.isfinite(final_data["U_wall"]).all()
        and np.isfinite(final_data["E_target"]).all()
    )
    solid = (labels == FCC) | (labels == ICOSAHEDRAL)
    solid_wall_fraction = (
        float(np.mean(final_data["U_wall"][solid] <= SOLID_WALL_NEGLIGIBLE_MAX))
        if np.any(solid)
        else 0.0
    )
    effective_ancestry: list[float] = []
    unique_ancestry: list[int] = []
    for run_id in range(config.independent_runs):
        selected_ancestry = final_data["ancestry_id"][
            final_data["run_id"] == run_id
        ]
        unique, counts = np.unique(selected_ancestry, return_counts=True)
        frequency = counts.astype(np.float64) / counts.sum()
        unique_ancestry.append(int(unique.size))
        effective_ancestry.append(1.0 / float(np.sum(frequency * frequency)))
    minimum_required_ancestry = max(
        10.0, MIN_ANCESTRY_FRACTION * config.population
    )
    all_acceptances = []
    for item in final_production_diagnostics["runs"]:
        all_acceptances.append(float(item["equilibration_acceptance"]))
        all_acceptances.extend(float(value) for value in item["draw_acceptances"])
    importance_ess_fractions = [
        float(item["importance_ess_fraction"])
        for item in final_production_diagnostics["runs"]
    ]
    scan_quench_failure_max = float(scan["quench_failure_rate"].max())
    scan_quench_failure_mean = float(scan["quench_failure_rate"].mean())
    selected_quench_failure = float(
        selected["selected_quench_failure_rate"]
    )
    selected_classification_failure = float(
        selected["selected_classification_failure_rate"]
    )
    final_quench_failure = float(
        final_diagnostics["quench_failure_rate"]
    )
    selected_se_max = max(
        float(selected["FCC_standard_error"]),
        float(selected["ICO_standard_error"]),
        float(selected["liquid_standard_error"]),
    )
    selected_fraction_array = np.asarray(
        [
            selected["FCC_fraction"],
            selected["ICO_fraction"],
            selected["liquid_fraction"],
        ],
        dtype=np.float64,
    )
    selected_se_array = np.asarray(
        [
            selected["FCC_standard_error"],
            selected["ICO_standard_error"],
            selected["liquid_standard_error"],
        ],
        dtype=np.float64,
    )
    consistency_tolerance = np.maximum(
        0.05,
        3.0 * np.sqrt(selected_se_array**2 + final_se**2),
    )
    final_scan_consistent = bool(
        np.all(np.abs(final_fraction - selected_fraction_array)
               <= consistency_tolerance)
    )
    checks = {
        "paper_scale_profile": bool(config.paper_scale),
        "mathematical_self_tests": bool(self_tests),
        "fcc_seed_energy": float(
            seed_diagnostics["fcc"]["selected_bare_energy"]
        )
        < -173.5,
        "snapshot_quench_failure_rate": (
            scan_quench_failure_max <= QUENCH_FAILURE_MAX
        ),
        "selected_snapshot_quench_failure_rate": (
            selected_quench_failure <= QUENCH_FAILURE_MAX
        ),
        "selected_snapshot_classification_failure_rate": (
            selected_classification_failure <= QUENCH_FAILURE_MAX
        ),
        "classifier_seed_separation": bool(
            classifier_diagnostics["seeds_separated"]
        ),
        "classifier_energy_order_consistency": bool(
            classifier_diagnostics["energy_order_consistent"]
        ),
        "classifier_crystallinity_order_consistency": bool(
            classifier_diagnostics["crystallinity_order_consistent"]
        ),
        "classifier_liquid_energy_breadth": bool(
            classifier_diagnostics["liquid_energy_broadest"]
        ),
        "representative_structures_from_physical_basins": not bool(
            classifier_diagnostics.get("representative_fallbacks", [])
        ),
        "temperature_selection_eligible": bool(
            selected["eligibility_constraints_satisfied"]
        ),
        "selected_run_uncertainty": selected_se_max <= BASIN_STANDARD_ERROR_MAX,
        "final_no_unclassified_samples": bool(np.all(classified)),
        "final_quench_failure_rate": (
            final_quench_failure <= QUENCH_FAILURE_MAX
        ),
        "final_fcc_fraction": float(final_fraction[FCC]) >= 0.05,
        "final_icosahedral_fraction": (
            float(final_fraction[ICOSAHEDRAL]) >= 0.05
        ),
        "final_liquid_fraction": float(final_fraction[LIQUID]) <= 0.10,
        "both_solid_basins_in_every_run": bool(
            np.all(per_run_fraction[:, FCC] > 0.0)
            and np.all(per_run_fraction[:, ICOSAHEDRAL] > 0.0)
        ),
        "final_run_uncertainty": bool(
            np.nanmax(final_se) <= BASIN_STANDARD_ERROR_MAX
        ),
        "final_mala_acceptance": bool(
            all(
                ACCEPTANCE_LOW <= value <= ACCEPTANCE_HIGH
                for value in all_acceptances
            )
        ),
        "finite_final_samples": bool(finite_samples),
        "rotation_permutation_energy_invariance": bool(
            final_diagnostics[
                "maximum_rotation_permutation_relative_error"
            ]
            <= ENERGY_INVARIANCE_RTOL
            or final_diagnostics[
                "maximum_rotation_permutation_energy_error"
            ]
            <= ENERGY_INVARIANCE_ATOL
        ),
        "solid_wall_negligible": (
            solid_wall_fraction >= SOLID_WALL_NEGLIGIBLE_FRACTION
        ),
        "ancestry_diversity": bool(
            min(effective_ancestry) >= minimum_required_ancestry
            and min(unique_ancestry) > 1
        ),
        "final_importance_ess": bool(
            min(importance_ess_fractions) >= FINAL_REWEIGHT_ESS_MIN_FRACTION
        ),
        "final_scan_fraction_consistency": final_scan_consistent,
    }
    scientific_checks = {
        key: value for key, value in checks.items() if key != "paper_scale_profile"
    }
    scientific_checks_passed = bool(all(scientific_checks.values()))
    validated_ground_truth = bool(config.paper_scale and all(checks.values()))
    warnings_list = [key for key, passed in checks.items() if not passed]
    report = {
        "validated_ground_truth": validated_ground_truth,
        "scientific_checks_passed": scientific_checks_passed,
        "profile": "paper" if config.paper_scale else "pilot",
        "checks": checks,
        "failed_checks": warnings_list,
        "thresholds": {
            "quench_failure_max": QUENCH_FAILURE_MAX,
            "resampling_ess_fraction": RESAMPLING_ESS_FRACTION,
            "basin_standard_error_max": BASIN_STANDARD_ERROR_MAX,
            "acceptance_range": [ACCEPTANCE_LOW, ACCEPTANCE_HIGH],
            "solid_wall_energy_max": SOLID_WALL_NEGLIGIBLE_MAX,
            "solid_wall_fraction_min": SOLID_WALL_NEGLIGIBLE_FRACTION,
            "importance_ess_fraction_min": FINAL_REWEIGHT_ESS_MIN_FRACTION,
            "effective_ancestry_min": minimum_required_ancestry,
        },
        "selected_temperature": float(selected["selected_temperature"]),
        "selected_beta": float(selected["selected_beta"]),
        "selected_fractions": {
            "FCC": float(selected["FCC_fraction"]),
            "ICOSAHEDRAL": float(selected["ICO_fraction"]),
            "LIQUID": float(selected["liquid_fraction"]),
        },
        "selected_standard_errors": {
            "FCC": float(selected["FCC_standard_error"]),
            "ICOSAHEDRAL": float(selected["ICO_standard_error"]),
            "LIQUID": float(selected["liquid_standard_error"]),
        },
        "final_fractions": {
            "FCC": float(final_fraction[FCC]),
            "ICOSAHEDRAL": float(final_fraction[ICOSAHEDRAL]),
            "LIQUID": float(final_fraction[LIQUID]),
        },
        "final_standard_errors": {
            "FCC": float(final_se[FCC]),
            "ICOSAHEDRAL": float(final_se[ICOSAHEDRAL]),
            "LIQUID": float(final_se[LIQUID]),
        },
        "quench_failure_rate": selected_quench_failure,
        "snapshot_quench_failure_rate_mean": scan_quench_failure_mean,
        "snapshot_quench_failure_rate_max": scan_quench_failure_max,
        "selected_snapshot_quench_failure_rate": (
            selected_quench_failure
        ),
        "selected_snapshot_classification_failure_rate": (
            selected_classification_failure
        ),
        "final_quench_failure_rate": final_quench_failure,
        "final_classification_failure_rate": float(np.mean(~classified)),
        "final_quench_failure_breakdown": {
            "collision": float(
                final_diagnostics["collision_failure_rate"]
            ),
            "nonfinite": float(
                final_diagnostics["nonfinite_failure_rate"]
            ),
            "iteration_limit": float(
                final_diagnostics["iteration_limit_failure_rate"]
            ),
            "retry_attempted": float(
                final_diagnostics["FIRE_retry_rate"]
            ),
        },
        "final_scan_fraction_absolute_difference": (
            np.abs(final_fraction - selected_fraction_array).tolist()
        ),
        "final_scan_fraction_consistency_tolerance": (
            consistency_tolerance.tolist()
        ),
        "final_acceptance_values": all_acceptances,
        "final_acceptance_mean": float(np.mean(all_acceptances)),
        "importance_ess_fractions": importance_ess_fractions,
        "unique_ancestry_by_run": unique_ancestry,
        "effective_ancestry_by_run": effective_ancestry,
        "solid_negligible_wall_fraction": solid_wall_fraction,
        "final_sample_count": int(labels.size),
        "relative_normalization_note": (
            "Only log[Z(beta)/Z(beta_start)] is estimated. Absolute Z is "
            "unknown, and the finite beta_start burn-in is approximate."
        ),
        "recommendation": (
            "See scaling_recommendations for failed-gate-specific actions."
            if not validated_ground_truth
            else "All authoritative validation gates passed."
        ),
    }
    scaling_recommendations: list[str] = []
    if not checks["ancestry_diversity"]:
        scaling_recommendations.append(
            "Increase population size or use PAPER_SCALE; thinning cannot "
            "restore lineages already lost during annealing."
        )
    if (
        not checks["selected_run_uncertainty"]
        or not checks["final_run_uncertainty"]
    ):
        scaling_recommendations.append(
            "Increase the number of independent runs; multiple draws from "
            "one run do not reduce between-run uncertainty."
        )
    if (
        not checks["snapshot_quench_failure_rate"]
        or not checks["final_quench_failure_rate"]
    ):
        scaling_recommendations.append(
            "Inspect FIRE failure breakdown and final force quantiles; "
            "increase the conservative retry budget if iteration-limit "
            "failures remain dominant."
        )
    if not checks["final_mala_acceptance"]:
        scaling_recommendations.append(
            "Increase auxiliary tuning steps and inspect acceptance by run."
        )
    if not checks["final_scan_fraction_consistency"]:
        scaling_recommendations.append(
            "Increase final equilibration and per-temperature MALA mutation "
            "before interpreting the selected basin fractions."
        )
    if not config.paper_scale:
        scaling_recommendations.append(
            "Pilot outputs are diagnostic only; set PAPER_SCALE=True for an "
            "authoritative validation attempt."
        )
    report["scaling_recommendations"] = scaling_recommendations
    return report


def export_sample_archives(
    output_dir: Path,
    final_data: Mapping[str, np.ndarray],
    *,
    beta_star: float,
    validated_ground_truth: bool,
    seed: int,
) -> tuple[Path, Path, dict[str, float]]:
    prefix = "ground_truth" if validated_ground_truth else "pilot"
    canonical_path = output_dir / f"{prefix}_canonical.npz"
    canonical_payload = dict(final_data)
    canonical_payload.update(
        {
            "beta": np.asarray(beta_star, dtype=np.float64),
            "temperature": np.asarray(1.0 / beta_star, dtype=np.float64),
        }
    )
    _atomic_npz(canonical_path, **canonical_payload)

    labels = final_data["labels"]
    successful = labels >= 0
    counts = np.bincount(labels[successful], minlength=3)[:3]
    rng = np.random.default_rng(seed + 880000)
    if counts.sum() == 0:
        probability = np.zeros(3, dtype=np.float64)
        indices = np.empty(0, dtype=np.int64)
        weights = np.empty(0, dtype=np.float64)
        retained_counts = np.zeros(3, dtype=np.int64)
    else:
        probability = counts.astype(np.float64) / counts.sum()
        included = np.where(counts > 0)[0]
        per_basin = int(np.min(counts[included]))
        selected_indices: list[np.ndarray] = []
        selected_weights: list[np.ndarray] = []
        retained_counts = np.zeros(3, dtype=np.int64)
        for physical in included:
            available = np.where(labels == physical)[0]
            chosen = rng.choice(available, size=per_basin, replace=False)
            selected_indices.append(chosen)
            selected_weights.append(
                np.full(
                    per_basin,
                    probability[physical] / per_basin,
                    dtype=np.float64,
                )
            )
            retained_counts[physical] = per_basin
        indices = np.concatenate(selected_indices)
        weights = np.concatenate(selected_weights)
        order = rng.permutation(indices.size)
        indices = indices[order]
        weights = weights[order]
        weights /= weights.sum()
    stratified_payload = {
        key: value[indices]
        for key, value in final_data.items()
        if isinstance(value, np.ndarray) and value.shape[:1] == labels.shape[:1]
    }
    stratified_payload.update(
        {
            "sample_weight": weights,
            "beta": np.asarray(beta_star, dtype=np.float64),
            "temperature": np.asarray(1.0 / beta_star, dtype=np.float64),
            "estimated_canonical_basin_probability": probability,
            "canonical_basin_counts": counts.astype(np.int64),
            "stratum_counts": retained_counts,
            "conditional_on_successful_classification": np.asarray(
                bool(np.any(~successful))
            ),
            "empty_due_to_classification_failure": np.asarray(
                counts.sum() == 0
            ),
        }
    )
    stratified_path = output_dir / f"{prefix}_stratified.npz"
    _atomic_npz(stratified_path, **stratified_payload)
    basin_weights = {
        FAMILY_NAMES[physical]: float(probability[physical])
        for physical in range(3)
    }
    return canonical_path, stratified_path, basin_weights


def generate_diagnostic_plots(
    output_dir: Path,
    scan: pd.DataFrame,
    history: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Any],
    model: Mapping[str, Any],
    analyses: Mapping[tuple[int, int], Mapping[str, np.ndarray]],
) -> None:
    ordered = scan.sort_values("T")
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for name, color in (
        ("FCC", "tab:blue"),
        ("ICO", "tab:orange"),
        ("liquid", "tab:green"),
    ):
        axis.errorbar(
            ordered["T"],
            ordered[f"{name}_fraction"],
            yerr=ordered[f"{name}_standard_error"],
            marker="o",
            markersize=3,
            linewidth=1.2,
            label=name,
            color=color,
        )
    axis.axvline(
        float(selected["selected_temperature"]),
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="selected",
    )
    axis.set(xlabel="Temperature T", ylabel="Basin fraction", ylim=(-0.03, 1.03))
    axis.legend()
    axis.grid(alpha=0.25)
    _atomic_figure(output_dir / "basin_fractions_vs_temperature.png", figure)

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    gap = -ordered["T"].to_numpy() * np.log(
        (ordered["FCC_fraction"].to_numpy() + SELECTION_EPSILON)
        / (ordered["ICO_fraction"].to_numpy() + SELECTION_EPSILON)
    )
    axis.plot(ordered["T"], gap, marker="o", markersize=3)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axvline(
        float(selected["selected_temperature"]),
        color="black",
        linestyle="--",
        linewidth=1.0,
    )
    axis.set(
        xlabel="Temperature T",
        ylabel=r"$-T\log(p_{\rm FCC}/p_{\rm ICO})$",
    )
    axis.grid(alpha=0.25)
    _atomic_figure(output_dir / "fcc_ico_free_energy_gap.png", figure)

    descriptor_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    for analysis in analyses.values():
        descriptors = np.asarray(analysis["descriptors"])
        labels = np.asarray(
            analysis.get("labels", _classifier_predict(descriptors, model))
        )
        valid = np.isfinite(descriptors).all(axis=1) & (labels >= 0)
        descriptor_rows.append(descriptors[valid])
        label_rows.append(labels[valid])
    descriptors = np.concatenate(descriptor_rows)
    labels = np.concatenate(label_rows)
    if descriptors.shape[0] > 20000:
        rng = np.random.default_rng(BASE_SEED + 42)
        subset = rng.choice(descriptors.shape[0], 20000, replace=False)
        descriptors = descriptors[subset]
        labels = labels[subset]
    projected = model["pca"].transform(model["scaler"].transform(descriptors))
    figure, axis = plt.subplots(figsize=(6.2, 5.0))
    for physical, color in (
        (FCC, "tab:blue"),
        (ICOSAHEDRAL, "tab:orange"),
        (LIQUID, "tab:green"),
    ):
        chosen = labels == physical
        axis.scatter(
            projected[chosen, 0],
            projected[chosen, 1],
            s=6,
            alpha=0.35,
            label=FAMILY_NAMES[physical],
            color=color,
            rasterized=True,
        )
    axis.set(xlabel="PCA 1", ylabel="PCA 2")
    axis.legend(markerscale=2)
    axis.grid(alpha=0.2)
    _atomic_figure(output_dir / "pca_scatter_by_basin.png", figure)

    selected_stage = int(selected["selected_stage"])
    energy_by_label: dict[int, list[np.ndarray]] = {
        FCC: [],
        ICOSAHEDRAL: [],
        LIQUID: [],
    }
    wall_by_label: dict[int, list[np.ndarray]] = {
        FCC: [],
        ICOSAHEDRAL: [],
        LIQUID: [],
    }
    for (stage, _), analysis in analyses.items():
        if stage != selected_stage:
            continue
        labels_here = np.asarray(analysis["labels"])
        for physical in range(3):
            chosen = labels_here == physical
            energy_by_label[physical].append(
                np.asarray(analysis["original_U_total"])[chosen]
            )
            wall_by_label[physical].append(
                np.asarray(analysis["original_U_wall"])[chosen]
            )
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for physical, color in (
        (FCC, "tab:blue"),
        (ICOSAHEDRAL, "tab:orange"),
        (LIQUID, "tab:green"),
    ):
        values = (
            np.concatenate(energy_by_label[physical])
            if energy_by_label[physical]
            else np.empty(0)
        )
        if values.size:
            axis.hist(
                values,
                bins=40,
                density=True,
                histtype="step",
                linewidth=1.4,
                label=FAMILY_NAMES[physical],
                color=color,
            )
    axis.set(xlabel="Total potential energy", ylabel="Density")
    axis.legend()
    axis.grid(alpha=0.2)
    _atomic_figure(
        output_dir / "selected_temperature_energy_histograms.png", figure
    )

    beta_values = []
    step_values = []
    acceptance_values = []
    for row in history:
        beta_values.append(float(row["beta"]))
        step_values.append(float(row["step_size"]))
        acceptance_values.append(float(np.mean(row["acceptance_by_run"])))
    figure, first_axis = plt.subplots(figsize=(7.0, 4.5))
    second_axis = first_axis.twinx()
    first_axis.plot(beta_values, acceptance_values, color="tab:blue", label="acceptance")
    second_axis.plot(beta_values, step_values, color="tab:red", label="step size")
    first_axis.axhspan(ACCEPTANCE_LOW, ACCEPTANCE_HIGH, alpha=0.12, color="tab:blue")
    first_axis.set(xlabel=r"Inverse temperature $\beta$", ylabel="MALA acceptance")
    second_axis.set_ylabel("MALA step size")
    first_axis.grid(alpha=0.2)
    _atomic_figure(output_dir / "mala_acceptance_and_step_size.png", figure)

    genealogy_rows = [
        row for row in history if "effective_ancestry_by_run" in row
    ]
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    axis.plot(
        [float(row["beta"]) for row in genealogy_rows],
        [
            float(np.mean(row["effective_ancestry_by_run"]))
            for row in genealogy_rows
        ],
        label="effective ancestry",
    )
    axis.plot(
        [float(row["beta"]) for row in genealogy_rows],
        [
            float(np.mean(row["unique_ancestry_by_run"]))
            for row in genealogy_rows
        ],
        label="unique ancestry",
    )
    axis.set(xlabel=r"Inverse temperature $\beta$", ylabel="Lineage count")
    axis.set_yscale("log")
    axis.legend()
    axis.grid(alpha=0.2)
    _atomic_figure(output_dir / "genealogical_diversity.png", figure)

    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    for physical, color in (
        (FCC, "tab:blue"),
        (ICOSAHEDRAL, "tab:orange"),
        (LIQUID, "tab:green"),
    ):
        values = (
            np.concatenate(wall_by_label[physical])
            if wall_by_label[physical]
            else np.empty(0)
        )
        if values.size:
            axis.hist(
                values,
                bins=40,
                histtype="step",
                linewidth=1.4,
                label=FAMILY_NAMES[physical],
                color=color,
            )
    axis.set(xlabel="Wall energy at selected T", ylabel="Count")
    axis.set_yscale("symlog", linthresh=1.0)
    axis.legend()
    axis.grid(alpha=0.2)
    _atomic_figure(output_dir / "wall_energy_diagnostics.png", figure)


def _execution_description() -> str:
    module_file = globals().get("__file__")
    if module_file:
        return f"{sys.executable} {Path(module_file).resolve()}"
    return "Complete source pasted into one ordinary Google Colab Python cell"


def _select_device(config: Config) -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        properties = torch.cuda.get_device_properties(device)
        memory_gib = properties.total_memory / (1024**3)
        print(
            "CUDA device: "
            f"{torch.cuda.get_device_name(device)}; "
            f"wheel CUDA={torch.version.cuda}; "
            f"memory={memory_gib:.1f} GiB"
        )
        return device
    if config.paper_scale:
        warnings.warn(
            "PAPER_SCALE is running without CUDA and will be extremely slow. "
            "On an NVIDIA Linux host, run `uv sync --python 3.11`, verify "
            "`torch.cuda.is_available()`, and launch with `uv run --no-sync`.",
            RuntimeWarning,
        )
    return torch.device("cpu")


def _write_readme(
    output_dir: Path,
    *,
    config: Config,
    selected: Mapping[str, Any],
    quality: Mapping[str, Any],
    canonical_path: Path,
    stratified_path: Path,
    basin_weights: Mapping[str, float],
) -> None:
    text = f"""LJ-38 population-annealing reference sample

Target
------
U_LJ = 4 * sum_(i<j) [r_ij^-12 - r_ij^-6], without a cutoff.
U_wall = {K_WALL} * sum_i relu(||x_i|| - {R_WALL})^4.
Every configuration is projected to zero center of mass.
The target is exp(-beta * (U_LJ + U_wall)).
This is a smooth finite spherical container, not free-space LJ-38.

Result
------
Profile: {"paper" if config.paper_scale else "pilot"}
Selected temperature: {float(selected["selected_temperature"]):.12g}
Selected beta: {float(selected["selected_beta"]):.12g}
Canonical sample count: {int(quality["final_sample_count"])}
Basin weights: {json.dumps(_json_ready(dict(basin_weights)), sort_keys=True)}
validated_ground_truth: {bool(quality["validated_ground_truth"])}
scientific_checks_passed: {bool(quality["scientific_checks_passed"])}
Selected / mean / maximum snapshot quench failure:
{float(quality["selected_snapshot_quench_failure_rate"]):.6g} /
{float(quality["snapshot_quench_failure_rate_mean"]):.6g} /
{float(quality["snapshot_quench_failure_rate_max"]):.6g}
Final quench / classification failure:
{float(quality["final_quench_failure_rate"]):.6g} /
{float(quality["final_classification_failure_rate"]):.6g}
Failed checks: {", ".join(quality["failed_checks"]) or "none"}

Files
-----
Canonical: {canonical_path}
Stratified: {stratified_path}
Quality report: {output_dir / "quality_report.json"}
Temperature scan: {output_dir / "temperature_scan.csv"}

Execution
---------
{_execution_description()}

The relative log-normalization estimate is log[Z(beta)/Z(1)]. Absolute Z is
unknown, and finite burn-in at beta=1 does not make that starting ensemble
mathematically exact. Annealing retains normalized particle weights and only
resamples below total ESS {RESAMPLING_ESS_FRACTION:.2f}; saved snapshots are
independent equal-weight resamples. Pilot completion alone is not authoritative
ground truth.
"""
    _atomic_text(output_dir / "README.txt", text)


def _print_final_summary(
    output_dir: Path,
    selected: Mapping[str, Any],
    quality: Mapping[str, Any],
    canonical_path: Path,
    stratified_path: Path,
) -> None:
    final_fraction = quality["final_fractions"]
    final_error = quality["final_standard_errors"]
    print("\n" + "=" * 72)
    print(
        f"selected T / beta: {float(selected['selected_temperature']):.8f} / "
        f"{float(selected['selected_beta']):.8f}"
    )
    print(f"canonical sample count: {quality['final_sample_count']}")
    print(
        "FCC / ICO / liquid fractions: "
        f"{float(final_fraction['FCC']):.6f} / "
        f"{float(final_fraction['ICOSAHEDRAL']):.6f} / "
        f"{float(final_fraction['LIQUID']):.6f}"
    )
    print(
        "standard errors: "
        f"{float(final_error['FCC']):.6f} / "
        f"{float(final_error['ICOSAHEDRAL']):.6f} / "
        f"{float(final_error['LIQUID']):.6f}"
    )
    print(
        "snapshot quench failure (selected / mean / max): "
        f"{quality['selected_snapshot_quench_failure_rate']:.6f} / "
        f"{quality['snapshot_quench_failure_rate_mean']:.6f} / "
        f"{quality['snapshot_quench_failure_rate_max']:.6f}"
    )
    print(
        "final quench / classification failure: "
        f"{quality['final_quench_failure_rate']:.6f} / "
        f"{quality['final_classification_failure_rate']:.6f}"
    )
    print(f"final acceptance: {quality['final_acceptance_mean']:.6f}")
    print(
        "effective ancestry by run: "
        + ", ".join(
            f"{value:.1f}" for value in quality["effective_ancestry_by_run"]
        )
    )
    print(
        f"validated_ground_truth = {quality['validated_ground_truth']}"
    )
    if quality["failed_checks"]:
        print("failed checks: " + ", ".join(quality["failed_checks"]))
        for recommendation in quality.get("scaling_recommendations", []):
            print(f"Recommendation: {recommendation}")
    print(f"canonical samples: {canonical_path}")
    print(f"stratified samples: {stratified_path}")
    print(f"quality report: {output_dir / 'quality_report.json'}")
    print("=" * 72)


def _completed_run(
    output_dir: Path, config: Config
) -> tuple[dict[str, Any], dict[str, Any], Path, Path] | None:
    marker = output_dir / "pipeline_complete.json"
    if not marker.exists():
        return None
    with marker.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("config_fingerprint") != _config_fingerprint(config):
        raise RuntimeError(
            "the completed output directory has a different configuration; "
            "delete it manually to restart"
        )
    selected_path = output_dir / "selected_temperature.json"
    quality_path = output_dir / "quality_report.json"
    canonical = Path(payload["canonical_path"])
    stratified = Path(payload["stratified_path"])
    required = (
        output_dir / "target_spec.json",
        output_dir / "temperature_scan.csv",
        selected_path,
        output_dir / "basin_classifier.joblib",
        canonical,
        stratified,
        output_dir / "representative_structures.xyz",
        quality_path,
        output_dir / "README.txt",
        *[output_dir / name for name in REQUIRED_DIAGNOSTIC_PNGS],
    )
    missing = [path.name for path in required if not path.exists()]
    if missing:
        warnings.warn(
            "completion marker is present but required artifacts are missing; "
            "the pipeline will repair them: " + ", ".join(missing),
            RuntimeWarning,
        )
        return None
    try:
        with np.load(canonical, allow_pickle=False) as data:
            canonical_required = {
                "x",
                "x_flat",
                "U_total",
                "U_LJ",
                "U_wall",
                "E_target",
                "labels",
                "beta",
                "temperature",
                "run_id",
                "ancestry_id",
                "canonical_sample_weight",
            }
            if not canonical_required.issubset(data.files):
                return None
        with np.load(stratified, allow_pickle=False) as data:
            if "sample_weight" not in data.files:
                return None
        xyz_text = (output_dir / "representative_structures.xyz").read_text(
            encoding="utf-8"
        )
        if sum(
            f"basin={name}" in xyz_text for name in FAMILY_NAMES.values()
        ) != 3:
            return None
    except (OSError, ValueError):
        return None
    with selected_path.open("r", encoding="utf-8") as handle:
        selected = json.load(handle)
    with quality_path.open("r", encoding="utf-8") as handle:
        quality = json.load(handle)
    return selected, quality, canonical, stratified


def _verify_output_configuration(output_dir: Path, config: Config) -> None:
    spec_path = output_dir / "target_spec.json"
    if not spec_path.exists():
        return
    with spec_path.open("r", encoding="utf-8") as handle:
        existing = json.load(handle)
    fingerprint = existing.get("config_fingerprint")
    if fingerprint is not None and fingerprint != _config_fingerprint(config):
        raise RuntimeError(
            "existing output uses a different configuration. Delete "
            f"{output_dir} manually before restarting."
        )


def main() -> None:
    config = make_config()
    output_dir = Path(config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _verify_output_configuration(output_dir, config)
    completed = _completed_run(output_dir, config)
    if completed is not None:
        selected, quality, canonical, stratified = completed
        print("A complete artifact set already exists; no work repeated.")
        _print_final_summary(
            output_dir, selected, quality, canonical, stratified
        )
        return

    device = _select_device(config)
    print(f"Device: {device}")
    print(
        f"Profile: {'PAPER SCALE' if config.paper_scale else 'DIAGNOSTIC PILOT'}; "
        f"population={config.population}, runs={config.independent_runs}"
    )
    if config.paper_scale:
        print(
            "\n*** PAPER_SCALE is intended for a compute cluster or repeated "
            "checkpointed sessions. It is not expected to finish in one "
            "ordinary Colab session. ***\n"
        )
    else:
        print(
            "\nThis is a pilot profile. Completion does not by itself make "
            "the result authoritative ground truth.\n"
        )
    _atomic_json(output_dir / "target_spec.json", _target_spec_payload(config))

    start_time = time.time()
    self_tests = run_self_tests()
    fcc_seed, ico_seed, liquid_pool, seed_diagnostics = _prepare_seeds(
        output_dir, config, device
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    history = run_population_annealing(
        output_dir,
        config,
        device,
        fcc_seed,
        ico_seed,
        liquid_pool,
    )
    (
        model,
        scan,
        selected,
        analyses,
    ) = analyze_snapshots_and_select_temperature(
        output_dir,
        config,
        device,
        history,
        fcc_seed,
        ico_seed,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    draw_paths, final_production_diagnostics = run_final_production(
        output_dir,
        config,
        device,
        history,
        selected,
    )
    final_data, final_diagnostics, final_representatives = (
        transform_classify_final_samples(
            draw_paths,
            model,
            beta_star=float(selected["selected_beta"]),
            config=config,
            device=device,
        )
    )
    if len(final_representatives) == 3:
        _write_representative_xyz(
            output_dir / "representative_structures.xyz",
            final_representatives,
        )

    with (output_dir / "classifier_diagnostics.json").open(
        "r", encoding="utf-8"
    ) as handle:
        classifier_diagnostics = json.load(handle)
    quality = build_quality_report(
        config=config,
        self_tests=self_tests,
        seed_diagnostics=seed_diagnostics,
        classifier_diagnostics=classifier_diagnostics,
        selected=selected,
        scan=scan,
        history=history,
        final_data=final_data,
        final_diagnostics=final_diagnostics,
        final_production_diagnostics=final_production_diagnostics,
    )
    quality["elapsed_seconds"] = time.time() - start_time
    quality["device"] = str(device)
    quality["library_versions"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": importlib.import_module("scipy").__version__,
        "pandas": pd.__version__,
        "scikit_learn": importlib.import_module("sklearn").__version__,
        "ase": importlib.import_module("ase").__version__,
    }
    _atomic_json(output_dir / "quality_report.json", quality)

    canonical_path, stratified_path, basin_weights = export_sample_archives(
        output_dir,
        final_data,
        beta_star=float(selected["selected_beta"]),
        validated_ground_truth=bool(quality["validated_ground_truth"]),
        seed=config.seed,
    )
    _atomic_json(
        output_dir / "target_spec.json",
        _target_spec_payload(
            config,
            selected_beta=float(selected["selected_beta"]),
            selected_temperature=float(selected["selected_temperature"]),
        ),
    )
    generate_diagnostic_plots(
        output_dir, scan, history, selected, model, analyses
    )
    _write_readme(
        output_dir,
        config=config,
        selected=selected,
        quality=quality,
        canonical_path=canonical_path,
        stratified_path=stratified_path,
        basin_weights=basin_weights,
    )
    _atomic_json(
        output_dir / "pipeline_complete.json",
        {
            "format_version": PIPELINE_FORMAT_VERSION,
            "config_fingerprint": _config_fingerprint(config),
            "canonical_path": str(canonical_path),
            "stratified_path": str(stratified_path),
            "validated_ground_truth": bool(quality["validated_ground_truth"]),
            "completed_at_unix_time": time.time(),
        },
    )
    _print_final_summary(
        output_dir, selected, quality, canonical_path, stratified_path
    )


if __name__ == "__main__":
    main()
