#!/usr/bin/env python3
"""
preprocess_dataset_v5.py  -  V5 data preparation on the Collect V5 data (Dataset_Simulink_Auto_V5): SMC attitude WITH integral action at the flown gains
(lambda 70.2, k 15.2, ki 8), |lx|,|ly| <= 0.10 m. Copy of preprocess_dataset_v4.py (untouched) with the V5 folders and one more hook-moment bin (>= 0.5 N.m).

Press Run in VS Code (everything is set in the USER CONFIGURATION block; no command line is needed). Output schema "4.1".

What is unchanged: preprocess_dataset_v3.py (imported, not modified) does the reading, the QC, the filtering, the labels
(tau_comp_raw = inverse-dynamics residual with the TRUE mp, lx, ly, independent of the controller), the 21 input channels
(drag-corrected T_psi + velocity), the train-only statistics and the soft-tanh normalisation. Same npz layout, so train_tcn_v3.py,
train_tcn_v3.py, train_tcn_v4.py and every evaluation tool read the result as is.

What V4 adds (each with its reason; rule 7 = hypothesis + falsifier):
  0. SEVERAL SOURCE FOLDERS (RAW_DIRS). The episode files of all folders are hard-linked (copied when linking fails) into
     OUT_DIR/_raw_links, preprocess_dataset_v3.py reads that folder, and the links are removed afterwards; file names must be unique
     across the sources (the script stops otherwise). The take-off margins of preprocess_dataset_v3.py are kept at their defaults:
     the 2026-12-16 test (30 files) showed that relaxing them adds only 1.1 % rows and none of them has an unconverged integral.
  1. NEED-STRATIFIED SPLIT. The v3 split key (trajectory, rod length, offset yes/no, mass, speed) does not look at the size of
     the hook moment need = mp * g * hypot(lx, ly) [N.m], and the pilot (326 files) holds only 40 episodes above 0.3 N.m and 5
     above 0.4. A random split can leave val/test with almost none of them, so the regime the flights E6-E8 live in (0.47-0.75
     N.m) could not be evaluated offline. Key here = (need bin, rod-length bin, speed bin).
     Falsifier: the printed 'need balance' table shows a need-bin share in some split that differs from the whole set by
     more than NEED_BALANCE_TOL (absolute), or a split without any episode of the top bin.
  2. LABEL SPLIT. tau_static_raw_<i> = causal first-order low-pass of tau_comp_raw_<i> (cut-off STATIC_CUTOFF_HZ, started at the
     first sample), tau_dynamic = label - static. Reason (pilot analysis): the static part (< 0.3 Hz) is almost a function of the
     applied torque (R2 0.99) while the dynamic part (std 0.03 vs 0.12 N.m) is not explained by it (R2 0.02-0.07), so a model that
     reads the applied torque learns the identity on the static part; the split lets the trainer weight / regularise the two
     parts separately. Stored in N.m, same shape as tau_comp_raw_<i>.
  3. GROUND-REFERENCED ALTITUDE (REBASE_Z_ENABLE). pos_z of the Collect logs starts at a random offset (2026-12-17, 600 V4 files: -1.74 .. +1.61 m,
     the integral of vel_z matches z - z(0) to 0.07-0.24 m, so the offset is a PX4 local-origin artefact; V2 and V3I show the same). The
     airborne rule of preprocess_dataset_v3.py uses the ABSOLUTE altitude -pos_z > L + margin, so with the offset 161 of 600 files kept
     >= 0.2 s of rows in which the payload still lay on the ground (98 of them with 30-90 deg 'swing') and 39 files lost > 1 s (median
     2 s) of the take-off. Here pos_z is shifted by its median over the first GROUND_REF_ROWS rows (the drone still sits on the ground:
     arming is 0.2-0.7 s after the first row) before the v3 segment extraction. pos_z is not a network input and the dynamics are
     invariant to a constant shift, so only the airborne mask changes. Falsifier: the printed 'ground reference' line reports the
     number of shifted files, and the lift-off time of the kept segments must then no longer depend on z(0).
  4. NEED METADATA in norm_stats.json: per-episode hook_need_nm, ecc_m, need_bin; v4_options (edges, cut-off) and diagnostics
     need_balance, so the trainer can oversample the high-need regime without recomputing anything.
"""
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.signal import lfilter

TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import preprocess_dataset_v3 as v3  # noqa: E402

# ==============================================================================
# USER CONFIGURATION
# ==============================================================================
PROJECT_ROOT = TRAINING_DIR.parent
PREPROCESS_MODE = "bc_test"                                               # "main" = the V5 training set | "bc_test" = the extrapolation test set (Dataset_Simulink_Auto_V5BC, never trained on)
MODE_FOLDERS = {"main": ("Dataset_Simulink_Auto_V5", "norm_dataset_v5"), "bc_test": ("Dataset_Simulink_Auto_V5BC", "norm_dataset_v5bc")}
if PREPROCESS_MODE not in MODE_FOLDERS:
    raise SystemExit(f"PREPROCESS_MODE must be one of {sorted(MODE_FOLDERS)}, got {PREPROCESS_MODE!r}")
RAW_DIRS = [PROJECT_ROOT / MODE_FOLDERS[PREPROCESS_MODE][0]]           # Collect V5 data (600 files planned; V4 is not mixed in: different lambda and offset range; sub-folders starting with '_' are skipped)
OUT_DIR = TRAINING_DIR / MODE_FOLDERS[PREPROCESS_MODE][1]              # output folder (new name per data set / option change; never overwrites another variant's folder)
INIT_PARAM = PROJECT_ROOT / "Collect__InitParam_V5.m"                  # nominal mq, Ixx, Iyy, Izz, g (the Collect V5 model's own parameters)
LINK_DIR_NAME = "_raw_links"                                           # temporary folder (inside OUT_DIR) that gathers the episode files of RAW_DIRS
EXCLUDED_DIR_PREFIX = "_"                                              # sub-folders of a source starting with this are skipped (_quarantine, _quarantine_joint)
EPISODE_FILE_GLOB = "traj_ob*.csv"                                     # episode file pattern (same as preprocess_dataset_v3.EPISODE_FILE_GLOB)
EXTRA_ARGS: List[str] = []                                             # extra preprocess_dataset_v3.py options, e.g. ["--cpu"], ["--seed", "7"]; the command line is appended after these
SCHEMA_VERSION_V4 = "4.1"                                              # v3 writes "4.0"; 4.1 = same layout + tau_static_raw_<i> + need metadata
REBASE_Z_ENABLE = 1                                                    # 1 = reference pos_z to the ground (see item 3 of the header); 0 = old behaviour (absolute pos_z)
GROUND_REF_ROWS = 20                                                   # first rows (0.16 s at 125 Hz, before arming) whose median pos_z is the ground reference
REBASE_REPORT_ABS_M = 0.3                                              # a file counts as 'shifted' in the report when |pos_z(0)| exceeds this
NEED_EDGES_NM = (0.02, 0.2, 0.3, 0.5)                                  # hook-moment need bins: [0, .02) concentric-like | [.02, .2) | [.2, .3) | [.3, .5) | >= .5 (flights at +0.08..+0.14 m need .63-1.1 N.m on the roll axis)
LENGTH_EDGES_M = (1.0, 1.5, 2.0)                                       # rod-length bins (as in preprocess_dataset_v3.py)
STATIC_CUTOFF_HZ = 0.3                                                 # causal first-order low-pass that defines the static part of the tau label
NEED_BALANCE_TOL = 0.08                                                # reporting tolerance: |share of a need bin in a split - share in the whole set|
OUT_NPZ_NAME = "norm_dataset.npz"                                      # file names written by preprocess_dataset_v3.py
OUT_JSON_NAME = "norm_stats.json"
TMP_NPZ_NAME = "norm_dataset.tmp.npz"                                  # rewrite is atomic: written here, then renamed over the v3 output
# ==============================================================================


REBASE_LOG: List[float] = []                                           # pos_z reference of every extracted file (filled by the wrapper below)


def make_ground_referenced_extract(original, ground_ref_rows: int, log: List[float]):
    """Wrap preprocess_dataset_v3.extract_clean_airborne_segments: pos_z -> pos_z - median(pos_z[:ground_ref_rows]) before the airborne mask."""
    def extract(df, *args, **kwargs):
        if df.empty:
            return original(df, *args, **kwargs)
        z0 = float(np.nanmedian(df["pos_z"].to_numpy(dtype=np.float64)[:ground_ref_rows]))
        log.append(z0)
        shifted = df.copy()
        shifted["pos_z"] = shifted["pos_z"] - z0
        return original(shifted, *args, **kwargs)
    return extract


def need_nm(ep: Dict[str, Any], g: float) -> float:
    return float(ep["true_mp"]) * g * float(np.hypot(ep["true_lx"], ep["true_ly"]))


def need_bin(value_nm: float) -> int:
    return int(np.searchsorted(np.asarray(NEED_EDGES_NM), value_nm, side="right"))


def make_need_stratified_split(g: float):
    """Drop-in replacement of v3.split_episodes_by_source_file (same signature and return value, same group-wise leak protection)."""
    def split(episodes_meta, val_ratio, test_ratio, seed, stratify_mass=True, holdout_fast_quantile=0.0):
        if not episodes_meta:
            raise ValueError("episodes_meta is empty.")
        if not (np.isfinite(val_ratio) and np.isfinite(test_ratio) and val_ratio >= 0.0 and test_ratio >= 0.0 and val_ratio + test_ratio < 1.0):
            raise ValueError(f"Invalid split ratios: val_ratio={val_ratio}, test_ratio={test_ratio}.")
        rng = np.random.default_rng(seed)
        file_to_ep_ids: Dict[str, List[int]] = {}
        file_meta: Dict[str, Dict[str, Any]] = {}
        file_speed: Dict[str, float] = {}
        seen = set()
        for ep in episodes_meta:
            episode_id = int(ep["episode_id"])
            if episode_id in seen:
                raise ValueError(f"Duplicate episode_id in metadata: {episode_id}")
            seen.add(episode_id)
            source = str(ep["source_file"]).replace("\\", "/")
            file_to_ep_ids.setdefault(source, []).append(episode_id)
            file_meta.setdefault(source, ep)
            file_speed[source] = max(file_speed.get(source, 0.0), float(ep.get("speed_p95_ms", 0.0)))
        speed_vals = np.array(list(file_speed.values()), dtype=np.float64)
        speed_edges = (np.quantile(speed_vals, np.linspace(0.0, 1.0, v3.SPEED_BIN_COUNT + 1)[1:-1])
                       if speed_vals.size >= v3.SPEED_BIN_COUNT else np.array([]))
        holdout: List[str] = []
        if holdout_fast_quantile > 0.0:
            thr = float(np.quantile(speed_vals, 1.0 - holdout_fast_quantile))
            holdout = sorted(f for f, v in file_speed.items() if v > thr)
            print(f"[SPLIT] fast hold-out: {len(holdout)} files with p95 speed > {thr:.2f} m/s go to TEST only")

        strata: Dict[Tuple[int, int, int], List[str]] = {}
        for source, meta in file_meta.items():
            if source in holdout:
                continue
            key = (need_bin(need_nm(meta, g)),
                   int(np.searchsorted(np.asarray(LENGTH_EDGES_M), float(meta["true_l"]), side="right")),
                   int(np.searchsorted(speed_edges, file_speed[source])) if speed_edges.size else 0)
            strata.setdefault(key, []).append(source)

        split_files: Dict[str, List[str]] = {"train": [], "val": [], "test": list(holdout)}
        err = {"test": 0.0, "val": 0.0}

        def assign(files: List[str]) -> None:
            files = sorted(files)
            rng.shuffle(files)
            n = len(files)
            raw_t = n * test_ratio + err["test"]
            n_t = max(0, min(int(np.floor(raw_t + 0.5)) if test_ratio > 0.0 else 0, n - 1))
            raw_v = n * val_ratio + err["val"]
            n_v = max(0, min(int(np.floor(raw_v + 0.5)) if val_ratio > 0.0 else 0, n - n_t - 1))
            err["test"], err["val"] = raw_t - n_t, raw_v - n_v
            n_tr = n - n_v - n_t
            split_files["train"].extend(files[:n_tr])
            split_files["val"].extend(files[n_tr:n_tr + n_v])
            split_files["test"].extend(files[n - n_t:] if n_t else [])

        singles: List[str] = []
        for key in sorted(strata):
            if len(strata[key]) == 1:
                singles.extend(strata[key])
            else:
                assign(strata[key])
        if len(singles) == 1:
            split_files["train"].extend(singles)
        elif len(singles) > 1:
            assign(singles)

        ids = {name: sorted(i for f in split_files[name] for i in file_to_ep_ids[f]) for name in ("train", "val", "test")}
        sets = [set(ids[n]) for n in ("train", "val", "test")]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise RuntimeError("Data leakage detected: episode IDs overlap across splits.")
        if not ids["train"]:
            raise RuntimeError("Train split is empty after stratification.")
        return ids["train"], ids["val"], ids["test"]
    return split


def static_label(tau_raw: np.ndarray, fs_hz: float) -> np.ndarray:
    """Causal first-order low-pass (cut-off STATIC_CUTOFF_HZ) of a (T, 2) label, started at its first sample."""
    a = 1.0 - float(np.exp(-2.0 * np.pi * STATIC_CUTOFF_HZ / fs_hz))
    out = np.empty_like(tau_raw, dtype=np.float64)
    for ax in range(tau_raw.shape[1]):
        y0 = float(tau_raw[0, ax])
        out[:, ax], _ = lfilter([a], [1.0, a - 1.0], tau_raw[:, ax].astype(np.float64), zi=[(1.0 - a) * y0])
    return out.astype(np.float32)


def need_balance(episodes: List[Dict[str, Any]], g: float) -> Dict[str, Any]:
    n_bins = len(NEED_EDGES_NM) + 1
    split_names = ("train", "val", "test")
    table: Dict[str, Any] = {}
    all_share = np.bincount([need_bin(need_nm(e, g)) for e in episodes], minlength=n_bins) / max(len(episodes), 1)
    table["all"] = {"episodes": len(episodes), "share_by_bin": all_share.tolist()}
    worst = 0.0
    for name in split_names:
        eps = [e for e in episodes if e["split"] == name]
        counts = np.bincount([need_bin(need_nm(e, g)) for e in eps], minlength=n_bins)
        steps = np.zeros(n_bins)
        for e in eps:
            steps[need_bin(need_nm(e, g))] += int(e["num_steps"])
        share = counts / max(len(eps), 1)
        worst = max(worst, float(np.max(np.abs(share - all_share))))
        table[name] = {"episodes": len(eps), "count_by_bin": counts.tolist(), "share_by_bin": share.tolist(),
                       "step_share_by_bin": (steps / max(steps.sum(), 1.0)).tolist()}
    table["max_abs_share_deviation"] = worst
    table["tolerance"] = NEED_BALANCE_TOL
    table["within_tolerance"] = bool(worst <= NEED_BALANCE_TOL)
    return table


def postprocess(out_dir: Path) -> None:
    npz_path, json_path, tmp_path = out_dir / OUT_NPZ_NAME, out_dir / OUT_JSON_NAME, out_dir / TMP_NPZ_NAME
    stats = json.loads(json_path.read_text(encoding="utf-8"))
    g = float(stats["physical_params"]["g"])
    fs_hz = float(stats["window_config"]["fs_hz"])
    episodes = stats["episodes_meta"]

    for ep in episodes:
        value = need_nm(ep, g)
        ep["hook_need_nm"] = value
        ep["ecc_m"] = float(np.hypot(ep["true_lx"], ep["true_ly"]))
        ep["need_bin"] = need_bin(value)

    with np.load(npz_path) as data:
        payload = {k: data[k] for k in data.files}
    rms = {"train": [0.0, 0.0, 0], "val": [0.0, 0.0, 0], "test": [0.0, 0.0, 0]}   # sum sq static, sum sq dynamic, rows
    for ep in episodes:
        i = int(ep["episode_id"])
        label = payload[f"tau_comp_raw_{i}"]
        static = static_label(label, fs_hz)
        payload[f"tau_static_raw_{i}"] = static
        r = rms[ep["split"]]
        r[0] += float(np.sum(static.astype(np.float64) ** 2))
        r[1] += float(np.sum((label.astype(np.float64) - static) ** 2))
        r[2] += int(label.size)

    balance = need_balance(episodes, g)
    stats["schema_version"] = SCHEMA_VERSION_V4
    z_ref = np.asarray(REBASE_LOG, dtype=np.float64)
    rebase = {"enabled": bool(REBASE_Z_ENABLE), "ground_ref_rows": GROUND_REF_ROWS, "files": int(z_ref.size),
              "files_shifted_abs_gt_m": int(np.sum(np.abs(z_ref) > REBASE_REPORT_ABS_M)), "report_threshold_m": REBASE_REPORT_ABS_M,
              "pos_z_ref_min_m": float(z_ref.min()) if z_ref.size else None, "pos_z_ref_max_m": float(z_ref.max()) if z_ref.size else None}
    stats["v4_options"] = {"need_edges_nm": list(NEED_EDGES_NM), "length_edges_m": list(LENGTH_EDGES_M),
                           "static_cutoff_hz": STATIC_CUTOFF_HZ, "split_key": "need_bin, rod_length_bin, speed_bin",
                           "extra_npz_arrays": "tau_static_raw_<i> (T,2) N.m; dynamic part = tau_comp_raw_<i> - tau_static_raw_<i>"}
    stats.setdefault("diagnostics", {})["ground_reference"] = rebase
    stats.setdefault("diagnostics", {})["need_balance"] = balance
    stats.setdefault("diagnostics", {})["label_split_rms_nm"] = {
        k: {"static": float(np.sqrt(v[0] / max(v[2], 1))), "dynamic": float(np.sqrt(v[1] / max(v[2], 1)))} for k, v in rms.items()}

    np.savez(tmp_path, **payload)
    json_path.write_text(json.dumps(v3._sanitize_for_json(stats), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_path, npz_path)

    edge_txt = ["<%.2f" % NEED_EDGES_NM[0]] + ["%.2f-%.2f" % (a, b) for a, b in zip(NEED_EDGES_NM[:-1], NEED_EDGES_NM[1:])] + [">=%.2f" % NEED_EDGES_NM[-1]]
    print("=" * 72)
    print(f"[V5] schema {SCHEMA_VERSION_V4}: tau_static_raw_<i> added for {len(episodes)} episodes (cut-off {STATIC_CUTOFF_HZ} Hz)")
    print(f"[V5] ground reference: enabled={rebase['enabled']}, {rebase['files']} files, {rebase['files_shifted_abs_gt_m']} shifted by more than "
          f"{REBASE_REPORT_ABS_M} m (pos_z(0) from {rebase['pos_z_ref_min_m']} to {rebase['pos_z_ref_max_m']} m)")
    print(f"[V5] need balance, hook moment [N.m] bins {edge_txt} (episodes per bin | share):")
    print(f"     {'all':6s} {balance['all']['episodes']:5d} | " + "  ".join(f"{s:5.1%}" for s in balance["all"]["share_by_bin"]))
    for name in ("train", "val", "test"):
        row = balance[name]
        print(f"     {name:6s} {row['episodes']:5d} | " + "  ".join(f"{s:5.1%}" for s in row["share_by_bin"]) +
              "  counts " + str(row["count_by_bin"]))
    print(f"[V5] max |share deviation| {balance['max_abs_share_deviation']:.3f} (tolerance {NEED_BALANCE_TOL}): "
          f"{'OK' if balance['within_tolerance'] else 'OUTSIDE tolerance - the falsifier of the need-stratified split fired'}")
    if min(balance[n]["count_by_bin"][-1] for n in ("train", "val", "test")) == 0:
        print("[V5] WARNING: a split holds no episode of the top need bin")
    for name, row in stats["diagnostics"]["label_split_rms_nm"].items():
        print(f"[V5] label RMS {name}: static {row['static']:.4f} N.m | dynamic {row['dynamic']:.4f} N.m")
    print("=" * 72)


def gather_sources(raw_dirs: List[Path], link_dir: Path) -> int:
    """Hard-link (or copy) every episode file of raw_dirs into link_dir/<ob_type_XX>/; returns the file count."""
    seen: Dict[str, Path] = {}
    n = 0
    for raw in raw_dirs:
        if not raw.is_dir():
            raise SystemExit(f"[V5] source folder not found: {raw}")
        for f in sorted(raw.rglob(EPISODE_FILE_GLOB)):
            rel = f.relative_to(raw)
            if any(part.startswith(EXCLUDED_DIR_PREFIX) for part in rel.parts[:-1]):
                continue
            key = f"{f.parent.name}/{f.name}"
            if key in seen:
                raise SystemExit(f"[V5] duplicate episode file name across sources: {key}\n  {seen[key]}\n  {f}")
            seen[key] = f
            dst = link_dir / f.parent.name / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)
            n += 1
    return n


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    out_dir = OUT_DIR.resolve()
    link_dir = out_dir / LINK_DIR_NAME
    sys.argv = [sys.argv[0], "--raw_dir", str(link_dir), "--out_dir", str(out_dir), "--init_param", str(INIT_PARAM)] + EXTRA_ARGS + sys.argv[1:]
    args = v3.parse_args()
    if (out_dir / OUT_NPZ_NAME).is_file():
        raise SystemExit(f"[V5] {out_dir} already holds a dataset: change OUT_DIR (or move that folder) so that no earlier variant is overwritten.")
    if link_dir.exists():
        shutil.rmtree(link_dir)
    n_files = gather_sources(RAW_DIRS, link_dir)
    print(f"[V5] {n_files} episode files from {len(RAW_DIRS)} sources linked into {link_dir}")
    try:
        params = v3.load_physical_params_from_matlab(Path(args.init_param))
        v3.split_episodes_by_source_file = make_need_stratified_split(float(params.g))
        if REBASE_Z_ENABLE:
            v3.extract_clean_airborne_segments = make_ground_referenced_extract(v3.extract_clean_airborne_segments, GROUND_REF_ROWS, REBASE_LOG)
        v3.build_dataset(args)
    finally:
        shutil.rmtree(link_dir, ignore_errors=True)
    postprocess(out_dir)


if __name__ == "__main__":
    main()
