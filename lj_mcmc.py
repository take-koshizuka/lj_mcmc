#!/usr/bin/env python3
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def wrapper(fn):
            return fn

        return wrapper


def pair_potential(r: np.ndarray, rm: float) -> np.ndarray:
    """LJ-style pair potential with minimum at r=rm: (rm/r)^12 - 2*(rm/r)^6."""
    inv = rm / r
    inv6 = inv ** 6
    return inv6 * (inv6 - 2.0)


def total_energy(positions: np.ndarray, rm: float) -> float:
    n = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]
    r = np.linalg.norm(diff, axis=-1)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    r = r[mask]
    r = np.clip(r, 1e-12, None)
    return float(pair_potential(r, rm).sum())


def particle_energy(positions: np.ndarray, i: int, rm: float) -> float:
    diff = positions[i] - positions
    r = np.linalg.norm(diff, axis=1)
    r[i] = np.inf
    r = np.clip(r, 1e-12, None)
    return float(pair_potential(r, rm).sum())


@njit(cache=True)
def _pair_potential_scalar(r: float, rm: float) -> float:
    inv = rm / r
    inv6 = inv ** 6
    return inv6 * (inv6 - 2.0)


@njit(cache=True)
def _total_energy_nb(positions: np.ndarray, rm: float) -> float:
    n = positions.shape[0]
    e = 0.0
    for i in range(n):
        xi0 = positions[i, 0]
        xi1 = positions[i, 1]
        xi2 = positions[i, 2]
        for j in range(i + 1, n):
            dx = xi0 - positions[j, 0]
            dy = xi1 - positions[j, 1]
            dz = xi2 - positions[j, 2]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            if r < 1e-12:
                r = 1e-12
            e += _pair_potential_scalar(r, rm)
    return e


@njit(cache=True)
def _particle_energy_nb(positions: np.ndarray, i: int, rm: float) -> float:
    n = positions.shape[0]
    e = 0.0
    xi0 = positions[i, 0]
    xi1 = positions[i, 1]
    xi2 = positions[i, 2]
    for j in range(n):
        if j == i:
            continue
        dx = xi0 - positions[j, 0]
        dy = xi1 - positions[j, 1]
        dz = xi2 - positions[j, 2]
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        if r < 1e-12:
            r = 1e-12
        e += _pair_potential_scalar(r, rm)
    return e


@njit(cache=True)
def _particle_energy_candidate_nb(
    positions: np.ndarray, i: int, cand: np.ndarray, rm: float
) -> float:
    n = positions.shape[0]
    e = 0.0
    xi0 = cand[0]
    xi1 = cand[1]
    xi2 = cand[2]
    for j in range(n):
        if j == i:
            continue
        dx = xi0 - positions[j, 0]
        dy = xi1 - positions[j, 1]
        dz = xi2 - positions[j, 2]
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        if r < 1e-12:
            r = 1e-12
        e += _pair_potential_scalar(r, rm)
    return e


@njit(cache=True)
def _center_positions_nb(positions: np.ndarray) -> None:
    n = positions.shape[0]
    m0 = 0.0
    m1 = 0.0
    m2 = 0.0
    for i in range(n):
        m0 += positions[i, 0]
        m1 += positions[i, 1]
        m2 += positions[i, 2]
    m0 /= n
    m1 /= n
    m2 /= n
    for i in range(n):
        positions[i, 0] -= m0
        positions[i, 1] -= m1
        positions[i, 2] -= m2


@njit(cache=True)
def _init_positions_nb(
    n: int, init_scale: float, rm: float, min_dist: float
) -> np.ndarray:
    pos = np.empty((n, 3), dtype=np.float64)
    min_r2 = (min_dist * rm) ** 2
    for i in range(n):
        placed = False
        cand = np.zeros(3, dtype=np.float64)
        for _ in range(10000):
            cand = np.random.normal(0.0, init_scale, 3)
            if i == 0:
                pos[i] = cand
                placed = True
                break
            ok = True
            for j in range(i):
                dx = pos[j, 0] - cand[0]
                dy = pos[j, 1] - cand[1]
                dz = pos[j, 2] - cand[2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < min_r2:
                    ok = False
                    break
            if ok:
                pos[i] = cand
                placed = True
                break
        if not placed:
            pos[i] = cand
    _center_positions_nb(pos)
    return pos


@njit(cache=True)
def _mcmc_chain_nb(
    n: int,
    rm: float,
    epsilon: float,
    tau: float,
    step_size: float,
    burnin: int,
    samples: int,
    thin: int,
    seed: int,
    init_scale: float,
    min_dist: float,
    confine_radius: float,
    adapt: bool,
    target_accept: float,
    adapt_interval: int,
    adapt_scale: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    np.random.seed(seed)
    positions = _init_positions_nb(n, init_scale, rm, min_dist)
    base_energy = _total_energy_nb(positions, rm)
    energy = (epsilon / tau) * base_energy

    total_steps = burnin + samples * thin
    out_positions = np.empty((samples, n, 3), dtype=np.float64)
    out_energies = np.empty(samples, dtype=np.float64)

    accepted = 0
    attempted = 0
    accepted_window = 0
    sample_idx = 0
    confine_r2 = confine_radius * confine_radius

    for step in range(total_steps):
        i = np.random.randint(0, n)
        proposal = positions[i].copy()
        proposal[0] += np.random.normal(0.0, step_size)
        proposal[1] += np.random.normal(0.0, step_size)
        proposal[2] += np.random.normal(0.0, step_size)

        if confine_radius > 0.0:
            r2p = proposal[0] * proposal[0] + proposal[1] * proposal[1] + proposal[2] * proposal[2]
            if r2p > confine_r2:
                accept = False
                delta = 0.0
            else:
                e_old = _particle_energy_nb(positions, i, rm)
                e_new = _particle_energy_candidate_nb(positions, i, proposal, rm)
                delta = (epsilon / tau) * (e_new - e_old)
                accept = (delta <= 0.0) or (np.random.random() < np.exp(-delta))
        else:
            e_old = _particle_energy_nb(positions, i, rm)
            e_new = _particle_energy_candidate_nb(positions, i, proposal, rm)
            delta = (epsilon / tau) * (e_new - e_old)
            accept = (delta <= 0.0) or (np.random.random() < np.exp(-delta))

        attempted += 1
        if accept:
            positions[i] = proposal
            _center_positions_nb(positions)
            energy += delta
            accepted += 1
            accepted_window += 1

        if adapt and step < burnin and (step + 1) % adapt_interval == 0:
            acc_rate = accepted_window / adapt_interval
            if acc_rate > target_accept:
                step_size *= adapt_scale
            else:
                step_size /= adapt_scale
            accepted_window = 0

        if step >= burnin and (step - burnin) % thin == 0:
            out_positions[sample_idx] = positions
            out_energies[sample_idx] = energy
            sample_idx += 1

    acceptance_rate = accepted / attempted if attempted > 0 else 0.0
    return out_positions, out_energies, acceptance_rate, step_size


def init_positions(
    n: int,
    rng: np.random.Generator,
    init_scale: float,
    rm: float,
    min_dist: float,
) -> np.ndarray:
    pos = np.empty((n, 3), dtype=float)
    min_r2 = (min_dist * rm) ** 2
    for i in range(n):
        for _ in range(10000):
            cand = rng.normal(scale=init_scale, size=3)
            if i == 0:
                pos[i] = cand
                break
            diff = pos[:i] - cand
            r2 = np.sum(diff * diff, axis=1)
            if np.all(r2 >= min_r2):
                pos[i] = cand
                break
        else:
            pos[i] = cand
    pos -= pos.mean(axis=0)
    return pos


@dataclass
class ChainResult:
    positions: np.ndarray
    energies: np.ndarray
    acceptance_rate: float
    final_step_size: float
    meta: Dict


def mcmc_chain_python(
    n: int,
    rm: float,
    epsilon: float,
    tau: float,
    step_size: float,
    burnin: int,
    samples: int,
    thin: int,
    seed: int,
    init_scale: float,
    min_dist: float,
    confine_radius: float,
    adapt: bool,
    target_accept: float,
    adapt_interval: int,
    adapt_scale: float,
) -> ChainResult:
    rng = np.random.default_rng(seed)
    positions = init_positions(n, rng, init_scale, rm, min_dist)
    base_energy = total_energy(positions, rm)
    energy = (epsilon / tau) * base_energy

    total_steps = burnin + samples * thin
    out_positions = np.empty((samples, n, 3), dtype=float)
    out_energies = np.empty(samples, dtype=float)

    accepted = 0
    attempted = 0
    accepted_window = 0
    sample_idx = 0

    for step in range(total_steps):
        i = int(rng.integers(0, n))
        proposal = positions[i] + rng.normal(scale=step_size, size=3)

        if confine_radius > 0.0 and np.linalg.norm(proposal) > confine_radius:
            accept = False
            delta = 0.0
        else:
            e_old = particle_energy(positions, i, rm)
            diff = proposal - positions
            r = np.linalg.norm(diff, axis=1)
            r[i] = np.inf
            r = np.clip(r, 1e-12, None)
            e_new = float(pair_potential(r, rm).sum())
            delta = (epsilon / tau) * (e_new - e_old)
            accept = (delta <= 0.0) or (rng.random() < np.exp(-delta))

        attempted += 1
        if accept:
            positions[i] = proposal
            positions -= positions.mean(axis=0)
            energy += delta
            accepted += 1
            accepted_window += 1

        if adapt and step < burnin and (step + 1) % adapt_interval == 0:
            acc_rate = accepted_window / adapt_interval
            if acc_rate > target_accept:
                step_size *= adapt_scale
            else:
                step_size /= adapt_scale
            accepted_window = 0

        if step >= burnin and (step - burnin) % thin == 0:
            out_positions[sample_idx] = positions
            out_energies[sample_idx] = energy
            sample_idx += 1

    acceptance_rate = accepted / attempted if attempted > 0 else 0.0
    meta = {
        "n": n,
        "rm": rm,
        "epsilon": epsilon,
        "tau": tau,
        "burnin": burnin,
        "samples": samples,
        "thin": thin,
        "seed": seed,
        "init_scale": init_scale,
        "min_dist": min_dist,
        "confine_radius": confine_radius,
        "adapt": adapt,
        "target_accept": target_accept,
        "adapt_interval": adapt_interval,
        "adapt_scale": adapt_scale,
    }
    return ChainResult(
        positions=out_positions,
        energies=out_energies,
        acceptance_rate=acceptance_rate,
        final_step_size=step_size,
        meta=meta,
    )


def mcmc_chain(
    n: int,
    rm: float,
    epsilon: float,
    tau: float,
    step_size: float,
    burnin: int,
    samples: int,
    thin: int,
    seed: int,
    init_scale: float,
    min_dist: float,
    confine_radius: float,
    adapt: bool,
    target_accept: float,
    adapt_interval: int,
    adapt_scale: float,
    use_jit: bool,
) -> ChainResult:
    if use_jit:
        if not HAS_NUMBA:
            raise SystemExit("Numba is not installed. Install numba or use --no-jit.")
        positions, energies, acceptance_rate, final_step_size = _mcmc_chain_nb(
            n=n,
            rm=rm,
            epsilon=epsilon,
            tau=tau,
            step_size=step_size,
            burnin=burnin,
            samples=samples,
            thin=thin,
            seed=seed,
            init_scale=init_scale,
            min_dist=min_dist,
            confine_radius=confine_radius,
            adapt=adapt,
            target_accept=target_accept,
            adapt_interval=adapt_interval,
            adapt_scale=adapt_scale,
        )
        meta = {
            "n": n,
            "rm": rm,
            "epsilon": epsilon,
            "tau": tau,
            "burnin": burnin,
            "samples": samples,
            "thin": thin,
            "seed": seed,
            "init_scale": init_scale,
            "min_dist": min_dist,
            "confine_radius": confine_radius,
            "adapt": adapt,
            "target_accept": target_accept,
            "adapt_interval": adapt_interval,
            "adapt_scale": adapt_scale,
            "use_jit": True,
        }
        return ChainResult(
            positions=positions,
            energies=energies,
            acceptance_rate=acceptance_rate,
            final_step_size=final_step_size,
            meta=meta,
        )

    result = mcmc_chain_python(
        n=n,
        rm=rm,
        epsilon=epsilon,
        tau=tau,
        step_size=step_size,
        burnin=burnin,
        samples=samples,
        thin=thin,
        seed=seed,
        init_scale=init_scale,
        min_dist=min_dist,
        confine_radius=confine_radius,
        adapt=adapt,
        target_accept=target_accept,
        adapt_interval=adapt_interval,
        adapt_scale=adapt_scale,
    )
    result.meta["use_jit"] = False
    return result


def save_chain(path: str, result: ChainResult, chain_id: int, elapsed_s: float) -> None:
    meta = dict(result.meta)
    meta.update(
        {
            "chain_id": chain_id,
            "acceptance_rate": result.acceptance_rate,
            "final_step_size": result.final_step_size,
            "elapsed_seconds": elapsed_s,
        }
    )
    np.savez_compressed(
        path,
        positions=result.positions,
        energies=result.energies,
        meta=json.dumps(meta),
    )


def run_chain_and_save(task: Tuple[int, str, Dict]) -> Dict:
    chain_id, out_path, params = task
    start = time.time()
    result = mcmc_chain(**params)
    elapsed = time.time() - start
    save_chain(out_path, result, chain_id=chain_id, elapsed_s=elapsed)
    return {
        "chain_id": chain_id,
        "path": out_path,
        "acceptance_rate": result.acceptance_rate,
        "final_step_size": result.final_step_size,
        "elapsed_seconds": elapsed,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LJ38 MCMC sampler")
    p.add_argument("--n", type=int, default=38, help="Number of particles (default: 38)")
    p.add_argument("--rm", type=float, default=1.0, help="r_m parameter (default: 1.0)")
    p.add_argument("--epsilon", type=float, default=1.0, help="epsilon parameter (default: 1.0)")
    p.add_argument("--tau", type=float, default=1.0, help="tau (temperature) parameter (default: 1.0)")
    p.add_argument("--step-size", type=float, default=0.15, help="Proposal step size")
    p.add_argument("--burnin", type=int, default=20000, help="Burn-in steps")
    p.add_argument("--samples", type=int, default=5000, help="Number of saved samples")
    p.add_argument("--thin", type=int, default=10, help="Save every k steps")
    p.add_argument("--chains", type=int, default=1, help="Number of chains")
    p.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    p.add_argument("--output", type=str, default="lj38_samples.npz", help="Output file or directory")
    p.add_argument("--init-scale", type=float, default=1.2, help="Init position scale")
    p.add_argument("--min-dist", type=float, default=0.7, help="Min initial distance (in units of rm)")
    p.add_argument(
        "--confine-radius",
        type=float,
        default=0.0,
        help="Reject moves with |x| > R (0 disables)",
    )
    p.add_argument("--adapt", action="store_true", help="Adapt step size during burn-in")
    p.add_argument("--target-accept", type=float, default=0.3, help="Target acceptance for adaptation")
    p.add_argument("--adapt-interval", type=int, default=1000, help="Adapt interval in steps")
    p.add_argument("--adapt-scale", type=float, default=1.1, help="Adapt scale factor")
    p.add_argument("--no-jit", action="store_true", help="Disable Numba JIT")
    p.add_argument("--parallel", action="store_true", help="Run chains in parallel (multiprocessing)")
    p.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes for --parallel (default: cpu count)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.thin <= 0:
        raise SystemExit("--thin must be positive")
    if args.samples <= 0:
        raise SystemExit("--samples must be positive")
    if args.burnin < 0:
        raise SystemExit("--burnin must be non-negative")
    if args.tau <= 0:
        raise SystemExit("--tau must be positive")
    if args.chains <= 0:
        raise SystemExit("--chains must be positive")

    use_jit = not args.no_jit
    if use_jit and not HAS_NUMBA:
        raise SystemExit("Numba is not installed. Install numba or use --no-jit.")

    if args.chains == 1:
        out_path = args.output
        start = time.time()
        result = mcmc_chain(
            n=args.n,
            rm=args.rm,
            epsilon=args.epsilon,
            tau=args.tau,
            step_size=args.step_size,
            burnin=args.burnin,
            samples=args.samples,
            thin=args.thin,
            seed=args.seed,
            init_scale=args.init_scale,
            min_dist=args.min_dist,
            confine_radius=args.confine_radius,
            adapt=args.adapt,
            target_accept=args.target_accept,
            adapt_interval=args.adapt_interval,
            adapt_scale=args.adapt_scale,
            use_jit=use_jit,
        )
        elapsed = time.time() - start
        save_chain(out_path, result, chain_id=0, elapsed_s=elapsed)
        print(f"Saved: {out_path}")
        print(f"Acceptance: {result.acceptance_rate:.3f}")
        print(f"Final step size: {result.final_step_size:.4f}")
        return

    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    tasks = []
    for c in range(args.chains):
        seed = int(args.seed + c)
        out_path = os.path.join(out_dir, f"chain_{c:04d}.npz")
        params = {
            "n": args.n,
            "rm": args.rm,
            "epsilon": args.epsilon,
            "tau": args.tau,
            "step_size": args.step_size,
            "burnin": args.burnin,
            "samples": args.samples,
            "thin": args.thin,
            "seed": seed,
            "init_scale": args.init_scale,
            "min_dist": args.min_dist,
            "confine_radius": args.confine_radius,
            "adapt": args.adapt,
            "target_accept": args.target_accept,
            "adapt_interval": args.adapt_interval,
            "adapt_scale": args.adapt_scale,
            "use_jit": use_jit,
        }
        tasks.append((c, out_path, params))

    if args.parallel and args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_chain_and_save, t): t[0] for t in tasks}
            for future in as_completed(futures):
                result = future.result()
                summary.append(result)
                print(
                    f"Saved: {result['path']} (accept={result['acceptance_rate']:.3f})"
                )
        summary.sort(key=lambda x: x["chain_id"])
    else:
        for task in tasks:
            result = run_chain_and_save(task)
            summary.append(result)
            print(f"Saved: {result['path']} (accept={result['acceptance_rate']:.3f})")

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
