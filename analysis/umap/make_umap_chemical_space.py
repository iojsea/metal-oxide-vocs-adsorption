from __future__ import annotations

import ast
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import torch
import umap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
OUTPUT_DIR = ROOT / "outputs" / "umap_chemical_space"

UMAP_PARAMS = {
    "n_neighbors": 15,
    "min_dist": 0.1,
    "metric": "euclidean",
    "random_state": 42,
    "init": "random",
    "verbose": True,
}

DATASET_SLUGS = {
    "OC22": "oc22",
    "Alloy+VOCs": "alloy_vocs",
    "ads0929": "ads0929",
}


@dataclass
class Sample:
    dataset: str
    sample_id: str
    crystal: str
    molecule: str
    adsorption_energy: float | None
    miller_h: float
    miller_k: float
    miller_l: float
    shift: float
    top: float
    crystal_graph: Path
    molecule_graph: Path
    extra: dict[str, Any]


def log(message: str) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def write_summary(summary: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def as_float(value: Any, default: float = np.nan) -> float:
    if value is None:
        return default
    try:
        if isinstance(value, float) and math.isnan(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def finite_or_none(value: Any) -> float | None:
    number = as_float(value, default=np.nan)
    return None if math.isnan(number) else number


def graph_pool_features(graph_path: Path, cache: dict[Path, np.ndarray]) -> np.ndarray:
    graph_path = graph_path.resolve()
    if graph_path in cache:
        return cache[graph_path]

    obj = torch.load(graph_path, map_location="cpu")
    atom = np.asarray(obj["atom_fea"], dtype=np.float32)
    nbr = np.asarray(obj["nbr_fea"], dtype=np.float32)

    if atom.ndim != 2:
        raise ValueError(f"{graph_path} atom_fea must be 2D, got {atom.shape}")
    if nbr.ndim == 3:
        nbr = nbr.reshape(-1, nbr.shape[-1])
    elif nbr.ndim != 2:
        raise ValueError(f"{graph_path} nbr_fea must be 2D or 3D, got {nbr.shape}")

    features = np.concatenate(
        [
            atom.mean(axis=0),
            atom.std(axis=0),
            atom.max(axis=0),
            nbr.mean(axis=0),
            nbr.std(axis=0),
            nbr.max(axis=0),
            np.array(
                [
                    as_float(obj.get("num_atoms"), default=float(atom.shape[0])),
                    float(atom.shape[0]),
                    float(nbr.shape[0]),
                ],
                dtype=np.float32,
            ),
        ]
    )
    cache[graph_path] = features
    return features


def parse_miller_idx(value: Any) -> tuple[float, float, float]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return (np.nan, np.nan, np.nan)
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return (np.nan, np.nan, np.nan)
    else:
        parsed = value
    if isinstance(parsed, (list, tuple)) and len(parsed) >= 3:
        return (as_float(parsed[0]), as_float(parsed[1]), as_float(parsed[2]))
    return (np.nan, np.nan, np.nan)


def normalize_oc22_adsorbate(value: Any) -> str:
    text = str(value).strip()
    text = re.sub(r"\s+", "", text)
    return text.replace("*", "star")


def build_oc22_molecule_map(molecule_graph_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for path in molecule_graph_dir.glob("*.pt"):
        match = re.match(r"ads_\d+_(.+)$", path.stem)
        if match:
            mapping[match.group(1)] = path
    return mapping


def add_skip(summary: dict[str, Any], dataset: str, reason: str) -> None:
    skipped = summary[dataset]["skipped"]
    skipped[reason] = skipped.get(reason, 0) + 1


def load_oc22_samples(summary: dict[str, Any], max_samples: int | None = None) -> list[Sample]:
    dataset = "OC22"
    base = DATA_DIR / "OC22"
    pairs_path = base / "pairs" / "adsorption_data.csv"
    crystal_dir = base / "crystal_graphs"
    molecule_dir = base / "molecule_graphs"
    molecule_map = build_oc22_molecule_map(molecule_dir)

    df = pd.read_csv(pairs_path)
    summary[dataset]["raw_rows"] = int(len(df))
    if max_samples and max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).sort_values("pair_id").reset_index(drop=True)
        summary[dataset]["sampled_rows"] = int(len(df))
        summary[dataset]["sampling_note"] = "OC22 rows were randomly sampled before graph matching."
    samples: list[Sample] = []

    missing_crystals: Counter[str] = Counter()
    missing_molecules: Counter[str] = Counter()

    for row in df.itertuples(index=False):
        mpid = str(row.mpid)
        adsorbate = str(row.adsorbate)
        crystal_graph = crystal_dir / f"{mpid}.pt"
        molecule_key = normalize_oc22_adsorbate(adsorbate)
        molecule_graph = molecule_map.get(molecule_key)

        if not crystal_graph.exists():
            missing_crystals[mpid] += 1
            add_skip(summary, dataset, "missing_crystal_graph")
            continue
        if molecule_graph is None or not molecule_graph.exists():
            missing_molecules[adsorbate] += 1
            add_skip(summary, dataset, "missing_molecule_graph")
            continue

        h, k, l = parse_miller_idx(row.miller_idx)
        samples.append(
            Sample(
                dataset=dataset,
                sample_id=str(row.pair_id),
                crystal=mpid,
                molecule=adsorbate,
                adsorption_energy=finite_or_none(row.adsorption_energy),
                miller_h=h,
                miller_k=k,
                miller_l=l,
                shift=as_float(row.shift),
                top=1.0 if bool(row.top) else 0.0,
                crystal_graph=crystal_graph,
                molecule_graph=molecule_graph,
                extra={
                    "system_id": row.system_id,
                    "config_id": row.config_id,
                    "energy_found": bool(row.energy_found),
                    "source_dataset": row.dataset,
                },
            )
        )

    summary[dataset]["used_rows"] = int(len(samples))
    summary[dataset]["missing_crystal_graph_top"] = dict(missing_crystals.most_common(20))
    summary[dataset]["missing_molecule_graph_top"] = dict(missing_molecules.most_common(20))
    summary[dataset]["unique_crystals_used"] = int(len({s.crystal for s in samples}))
    summary[dataset]["unique_molecules_used"] = int(len({s.molecule for s in samples}))
    return samples


def load_prepared_samples(dataset: str, dataset_dir: Path, summary: dict[str, Any]) -> list[Sample]:
    data_path = dataset_dir / "prepared_data" / "adsorption_data.json"
    graph_dir = dataset_dir / "prepared_data"
    crystal_dir = graph_dir / "crystal_graphs"
    molecule_dir = graph_dir / "molecule_graphs"

    payload = json.loads(data_path.read_text(encoding="utf-8"))
    rows = payload.get("data", [])
    summary[dataset]["raw_rows"] = int(len(rows))
    summary[dataset]["metadata"] = payload.get("metadata", {})

    samples: list[Sample] = []
    missing_crystals: Counter[str] = Counter()
    missing_molecules: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        crystal = str(row.get("crystal_name", "")).strip()
        molecule = str(row.get("molecule_name", "")).strip()
        crystal_graph = crystal_dir / f"{crystal}.pt"
        molecule_graph = molecule_dir / f"{molecule}.pt"

        if not crystal_graph.exists():
            missing_crystals[crystal] += 1
            add_skip(summary, dataset, "missing_crystal_graph")
            continue
        if not molecule_graph.exists():
            missing_molecules[molecule] += 1
            add_skip(summary, dataset, "missing_molecule_graph")
            continue

        samples.append(
            Sample(
                dataset=dataset,
                sample_id=f"{crystal}-{molecule}-{idx}",
                crystal=crystal,
                molecule=molecule,
                adsorption_energy=finite_or_none(row.get("adsorption_energy")),
                miller_h=as_float(row.get("miller_h")),
                miller_k=as_float(row.get("miller_k")),
                miller_l=as_float(row.get("miller_l")),
                shift=np.nan,
                top=np.nan,
                crystal_graph=crystal_graph,
                molecule_graph=molecule_graph,
                extra={},
            )
        )

    summary[dataset]["used_rows"] = int(len(samples))
    summary[dataset]["missing_crystal_graph_top"] = dict(missing_crystals.most_common(20))
    summary[dataset]["missing_molecule_graph_top"] = dict(missing_molecules.most_common(20))
    summary[dataset]["unique_crystals_used"] = int(len({s.crystal for s in samples}))
    summary[dataset]["unique_molecules_used"] = int(len({s.molecule for s in samples}))
    return samples


def build_feature_table(samples: list[Sample], summary: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    cache: dict[Path, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    feature_rows: list[np.ndarray] = []
    failed_graphs: defaultdict[str, Counter[str]] = defaultdict(Counter)

    for sample in samples:
        try:
            crystal_features = graph_pool_features(sample.crystal_graph, cache)
            molecule_features = graph_pool_features(sample.molecule_graph, cache)
        except Exception as exc:
            failed_graphs[sample.dataset][type(exc).__name__] += 1
            add_skip(summary, sample.dataset, "graph_load_error")
            continue

        structural_features = np.array(
            [sample.miller_h, sample.miller_k, sample.miller_l, sample.shift, sample.top],
            dtype=np.float32,
        )
        feature_rows.append(np.concatenate([crystal_features, molecule_features, structural_features]))

        rows.append(
            {
                "dataset": sample.dataset,
                "sample_id": sample.sample_id,
                "crystal": sample.crystal,
                "molecule": sample.molecule,
                "adsorption_energy": sample.adsorption_energy,
                "miller_h": sample.miller_h,
                "miller_k": sample.miller_k,
                "miller_l": sample.miller_l,
                "shift": sample.shift,
                "top": sample.top,
                "crystal_graph": str(sample.crystal_graph),
                "molecule_graph": str(sample.molecule_graph),
                **sample.extra,
            }
        )

    if not feature_rows:
        raise RuntimeError("No usable samples were found.")

    features = np.vstack(feature_rows).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    summary["feature_dimension"] = int(features.shape[1])
    summary["graph_files_loaded"] = int(len(cache))
    for dataset, counter in failed_graphs.items():
        summary[dataset]["graph_load_errors"] = dict(counter)
    return pd.DataFrame(rows), features


def scale_and_reduce_features(
    features: np.ndarray,
    pca_components: int,
    summary: dict[str, Any],
) -> np.ndarray:
    scaled = StandardScaler().fit_transform(features)
    summary["scaled_feature_shape"] = [int(scaled.shape[0]), int(scaled.shape[1])]

    max_components = min(scaled.shape[0] - 1, scaled.shape[1])
    if pca_components > 0 and max_components > pca_components:
        log(f"Running PCA pre-reduction: {scaled.shape[1]} -> {pca_components} dimensions")
        reducer = PCA(n_components=pca_components, random_state=42)
        reduced = reducer.fit_transform(scaled)
        summary["pca"] = {
            "enabled": True,
            "components": int(pca_components),
            "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum()),
        }
        return reduced

    summary["pca"] = {"enabled": False, "reason": "feature dimension is already small enough"}
    return scaled


def fit_umap(
    points: pd.DataFrame,
    features: np.ndarray,
    summary: dict[str, Any],
    fit_sample_size: int | None = None,
) -> pd.DataFrame:
    reduced_features = scale_and_reduce_features(features, int(summary["pca_components"]), summary)
    reducer = umap.UMAP(**UMAP_PARAMS)

    if fit_sample_size and fit_sample_size > 0 and len(points) > fit_sample_size:
        rng = np.random.default_rng(42)
        fit_idx = np.sort(rng.choice(len(points), size=fit_sample_size, replace=False))
        log(f"Fitting UMAP on {len(fit_idx):,} representative points, then transforming {len(points):,} total points")
        reducer.fit(reduced_features[fit_idx])
        embedding = reducer.transform(reduced_features)
        summary["umap_fit_mode"] = {
            "mode": "fit_sample_then_transform_all",
            "fit_sample_size": int(fit_sample_size),
            "total_points": int(len(points)),
        }
    else:
        log(f"Fitting UMAP on all {len(points):,} points")
        embedding = reducer.fit_transform(reduced_features)
        summary["umap_fit_mode"] = {
            "mode": "fit_all",
            "total_points": int(len(points)),
        }

    result = points.copy()
    result["UMAP1"] = embedding[:, 0]
    result["UMAP2"] = embedding[:, 1]
    summary["umap_params"] = UMAP_PARAMS
    summary["total_points"] = int(len(result))
    return result


def write_single_dataset_plots(points: pd.DataFrame, dataset: str, output_dir: Path) -> None:
    slug = DATASET_SLUGS[dataset]
    df = points[points["dataset"] == dataset].copy()
    df["energy_label"] = df["adsorption_energy"].map(lambda x: "missing" if pd.isna(x) else f"{x:.4g}")

    fig = px.scatter(
        df,
        x="UMAP1",
        y="UMAP2",
        color="adsorption_energy",
        color_continuous_scale="Viridis",
        hover_data={
            "dataset": True,
            "sample_id": True,
            "crystal": True,
            "molecule": True,
            "adsorption_energy": ":.5f",
            "miller_h": True,
            "miller_k": True,
            "miller_l": True,
            "UMAP1": ":.4f",
            "UMAP2": ":.4f",
        },
        title=f"{dataset} UMAP Chemical Space",
        template="plotly_white",
        render_mode="webgl",
    )
    fig.update_traces(marker={"size": 5, "opacity": 0.8})
    fig.write_html(output_dir / f"{slug}_umap.html", include_plotlyjs="cdn")

    fig_mpl, ax = plt.subplots(figsize=(8, 6), dpi=160)
    present = df["adsorption_energy"].notna()
    if present.any():
        scatter = ax.scatter(
            df.loc[present, "UMAP1"],
            df.loc[present, "UMAP2"],
            c=df.loc[present, "adsorption_energy"],
            cmap="viridis",
            s=10,
            alpha=0.82,
            linewidths=0,
        )
        fig_mpl.colorbar(scatter, ax=ax, label="Adsorption energy")
    if (~present).any():
        ax.scatter(
            df.loc[~present, "UMAP1"],
            df.loc[~present, "UMAP2"],
            c="#b8b8b8",
            s=10,
            alpha=0.65,
            linewidths=0,
            label="Missing energy",
        )
        ax.legend(loc="best", frameon=False)
    ax.set_title(f"{dataset} UMAP Chemical Space")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.grid(alpha=0.18)
    fig_mpl.tight_layout()
    fig_mpl.savefig(output_dir / f"{slug}_umap.png")
    plt.close(fig_mpl)


def write_combined_plots(points: pd.DataFrame, output_dir: Path) -> None:
    fig = px.scatter(
        points,
        x="UMAP1",
        y="UMAP2",
        color="dataset",
        hover_data={
            "dataset": True,
            "sample_id": True,
            "crystal": True,
            "molecule": True,
            "adsorption_energy": ":.5f",
            "miller_h": True,
            "miller_k": True,
            "miller_l": True,
            "UMAP1": ":.4f",
            "UMAP2": ":.4f",
        },
        title="Combined UMAP Chemical Space",
        template="plotly_white",
        render_mode="webgl",
    )
    fig.update_traces(marker={"size": 5, "opacity": 0.72})
    fig.write_html(output_dir / "combined_umap.html", include_plotlyjs="cdn")

    fig_mpl, ax = plt.subplots(figsize=(8, 6), dpi=160)
    palette = {
        "OC22": "#2f6db3",
        "Alloy+VOCs": "#d95f02",
        "ads0929": "#1b9e77",
    }
    for dataset, df in points.groupby("dataset", sort=False):
        ax.scatter(
            df["UMAP1"],
            df["UMAP2"],
            s=10,
            alpha=0.72,
            linewidths=0,
            label=dataset,
            c=palette.get(dataset, None),
        )
    ax.set_title("Combined UMAP Chemical Space")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.grid(alpha=0.18)
    ax.legend(loc="best", frameon=False)
    fig_mpl.tight_layout()
    fig_mpl.savefig(output_dir / "combined_umap.png")
    plt.close(fig_mpl)


def validate_outputs(points: pd.DataFrame, output_dir: Path, summary: dict[str, Any]) -> None:
    expected = [
        "oc22_umap.png",
        "oc22_umap.html",
        "alloy_vocs_umap.png",
        "alloy_vocs_umap.html",
        "ads0929_umap.png",
        "ads0929_umap.html",
        "combined_umap.png",
        "combined_umap.html",
        "umap_points.csv",
        "run_summary.json",
    ]
    files = {}
    for name in expected:
        path = output_dir / name
        files[name] = {"exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0}
    summary["output_files"] = files
    summary["points_by_dataset"] = {
        key: int(value) for key, value in points["dataset"].value_counts().to_dict().items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create UMAP chemical space visualizations.")
    parser.add_argument(
        "--oc22-max-samples",
        type=int,
        default=0,
        help="Optional random sample size for OC22 before graph matching. 0 means use all rows.",
    )
    parser.add_argument(
        "--fit-sample-size",
        type=int,
        default=0,
        help="Optional UMAP fit sample size, then transform all points. 0 means fit all points.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help="PCA components before UMAP. Use 0 to disable PCA pre-reduction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "root": str(ROOT),
        "output_dir": str(OUTPUT_DIR),
        "datasets": list(DATASET_SLUGS),
        "pca_components": int(args.pca_components),
    }
    for dataset in DATASET_SLUGS:
        summary[dataset] = {"skipped": {}}

    samples: list[Sample] = []
    log("Loading OC22 samples")
    samples.extend(load_oc22_samples(summary, max_samples=args.oc22_max_samples or None))
    log(f"OC22 usable samples: {summary['OC22']['used_rows']:,}")
    write_summary(summary, OUTPUT_DIR)

    log("Loading Alloy+VOCs samples")
    samples.extend(load_prepared_samples("Alloy+VOCs", DATA_DIR / "Alloy+VOCs", summary))
    log(f"Alloy+VOCs usable samples: {summary['Alloy+VOCs']['used_rows']:,}")
    write_summary(summary, OUTPUT_DIR)

    log("Loading ads0929 samples")
    samples.extend(load_prepared_samples("ads0929", DATA_DIR / "ads0929", summary))
    log(f"ads0929 usable samples: {summary['ads0929']['used_rows']:,}")
    write_summary(summary, OUTPUT_DIR)

    log("Building pooled graph feature table")
    points, features = build_feature_table(samples, summary)
    log(f"Feature matrix shape: {features.shape[0]:,} x {features.shape[1]:,}")
    write_summary(summary, OUTPUT_DIR)

    points = fit_umap(points, features, summary, fit_sample_size=args.fit_sample_size or None)
    log("Writing point table")

    points.to_csv(OUTPUT_DIR / "umap_points.csv", index=False, encoding="utf-8-sig")
    write_summary(summary, OUTPUT_DIR)

    for dataset in DATASET_SLUGS:
        log(f"Writing plots for {dataset}")
        write_single_dataset_plots(points, dataset, OUTPUT_DIR)
        write_summary(summary, OUTPUT_DIR)
    log("Writing combined plots")
    write_combined_plots(points, OUTPUT_DIR)

    validate_outputs(points, OUTPUT_DIR, summary)
    write_summary(summary, OUTPUT_DIR)
    validate_outputs(points, OUTPUT_DIR, summary)
    write_summary(summary, OUTPUT_DIR)

    log(f"Wrote UMAP outputs to: {OUTPUT_DIR}")
    print(json.dumps(summary["points_by_dataset"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
