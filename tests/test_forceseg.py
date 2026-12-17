"""Pytest verification suite for ForceSeg-MCP (Challenge 1.13)."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.active_mapping import run_active_force_mapping_benchmark
from forceseg.dt_twin import ForceSpec_DigitalTwin, apply_dt_artefact
from forceseg.features import compute_tabor_parameter, extract_nanomechanical_features
from forceseg.io_nanosurf import discover_nhf_files, load_nanosurf_nhf
from forceseg.segment import segment_force_volume
from forceseg.synthetic_bench import generate_synthetic_polymer_cube
from forceseg.valency_agent import build_polymer_valency_queries, score_polymer_attributions
from forceseg.paradigms.harmonic_spectral import run_harmonic_spectral_segmentation
from forceseg.paradigms.trace_retrace_ssl import run_trace_retrace_ssl_segmentation
from forceseg.paradigms.superpixel_rag import run_superpixel_rag_segmentation
from forceseg.paradigms.unmixing_nmf import run_hyperspectral_unmixing
from forceseg.paradigms.global_atlas import build_global_material_atlas
from forceseg.paradigms.compression_trifecta import run_compression_trifecta_ablation
from forceseg.advanced.fusion_and_metrology import (
    extract_polymer_droplet_and_interphase_metrology,
    run_forceseg_fusion,
)
from forceseg.advanced.streaming_and_topology import (
    estimate_k_persistent_homology,
    run_streaming_early_stopping,
)


def test_tabor_parameter_regimes() -> None:
    dmt = compute_tabor_parameter(modulus_gpa=10.0, adhesion_nN=0.5, tip_radius_nm=5.0)
    assert dmt["recommended_model"] == "DMT"
    jkr = compute_tabor_parameter(modulus_gpa=0.05, adhesion_nN=12.0, tip_radius_nm=10.0)
    assert jkr["recommended_model"] == "JKR"


def test_synthetic_k1_and_k2_exact_recovery() -> None:
    c1 = generate_synthetic_polymer_cube(k_true=1, shape=(48, 48), seed=11)
    r1 = segment_force_volume(c1, extract_nanomechanical_features(c1))
    assert r1.estimated_k == 1

    c2 = generate_synthetic_polymer_cube(k_true=2, shape=(48, 48), seed=12)
    r2 = segment_force_volume(c2, extract_nanomechanical_features(c2))
    assert r2.estimated_k == 2
    ari = adjusted_rand_score(c2.ground_truth_labels.ravel(), r2.labels.ravel())
    assert ari > 0.85


def test_dt_microscope_mount_and_active_mapping() -> None:
    cube = generate_synthetic_polymer_cube(k_true=2, shape=(32, 32), seed=21)
    feat = extract_nanomechanical_features(cube)
    twin = ForceSpec_DigitalTwin(cube, feat)
    pt = twin.acquire_point_spectrum(5, 7)
    assert pt["force_nN"].shape == (cube.force_nN.shape[2],)
    assert twin.n_curves_acquired == 1

    blunt = apply_dt_artefact(
        feat.maps["adhesion_nN"],
        [{"effect": "real_tip", "kwargs": {"r_tip": 0.05}}],
        cube.scan_size_um,
    )
    assert blunt.shape == feat.maps["adhesion_nN"].shape

    active = run_active_force_mapping_benchmark(cube, feat, init_frac=0.05, max_frac=0.18, batch_size=30, seed=7)
    assert active["history"][-1]["ARI_active"] > 0.75
    assert active["history"][-1]["time_saved_pct"] > 80.0


def test_valency_query_builder_and_scoring() -> None:
    fake_stats = [
        {
            "phase_id": 0,
            "area_pct": 70.0,
            "modulus_dmt_gpa_median": 0.12,
            "modulus_jkr_gpa_median": 0.09,
            "adhesion_nN_median": 12.0,
            "dissipation_aJ_median": 2400.0,
            "tabor_mu": 14.5,
            "contact_regime": "JKR",
        },
        {
            "phase_id": 1,
            "area_pct": 30.0,
            "modulus_dmt_gpa_median": 2.9,
            "modulus_jkr_gpa_median": 2.4,
            "adhesion_nN_median": 3.0,
            "dissipation_aJ_median": 600.0,
            "tabor_mu": 0.45,
            "contact_regime": "Maugis-Dugdale Transition",
        },
    ]
    qs = build_polymer_valency_queries(fake_stats)
    assert len(qs) == 6
    cards = score_polymer_attributions(fake_stats, {"connection_status": "offline_test", "query_results": []})
    assert "LDPE" in cards[0]["top_candidate"] or "PDMS" in cards[0]["top_candidate"]
    assert "Polystyrene" in cards[1]["top_candidate"] or "PMMA" in cards[1]["top_candidate"]


def test_real_nanosurf_nhf_loader_smoke() -> None:
    files = discover_nhf_files(ROOT / "data" / "raw")
    if not files:
        return
    cube = load_nanosurf_nhf(files[0], stride=32)
    assert cube.topography_nm.shape == (16, 16)
    assert cube.force_nN.shape == (16, 16, 612)
    assert np.isfinite(cube.force_nN).all()


def test_all_six_novel_paradigms_smoke() -> None:
    c1 = generate_synthetic_polymer_cube(k_true=2, shape=(24, 24), n_pts=128, seed=31)
    c2 = generate_synthetic_polymer_cube(k_true=2, shape=(24, 24), n_pts=128, seed=32)
    f1 = extract_nanomechanical_features(c1)
    f2 = extract_nanomechanical_features(c2)

    p1 = run_harmonic_spectral_segmentation(c1)
    assert p1["labels"].shape == (24, 24) and p1["estimated_k"] >= 1

    p2 = run_trace_retrace_ssl_segmentation(c1, c1)
    assert p2["labels"].shape == (24, 24) and len(p2["canonical_correlations"]) == 4

    p3 = run_superpixel_rag_segmentation(c1, f1, n_superpixels=28)
    assert p3["labels"].shape == (24, 24) and p3["estimated_k"] >= 2

    p4 = run_hyperspectral_unmixing(c1, k_override=2)
    assert p4["abundance_maps"].shape == (24, 24, 2)
    assert np.allclose(np.sum(p4["abundance_maps"], axis=-1), 1.0, atol=1e-4)

    p5 = build_global_material_atlas([c1, c2], [f1, f2])
    assert p5["n_scans_pooled"] == 2 and p5["global_k"] >= 1

    p6 = run_compression_trifecta_ablation(c1)
    assert len(p6) == 6 and p6[0]["seg_ARI_1_13"] == 1.0


def test_advanced_fusion_metrology_streaming_topology() -> None:
    c1 = generate_synthetic_polymer_cube(k_true=2, shape=(24, 24), n_pts=128, seed=41)
    f1 = extract_nanomechanical_features(c1)
    r1 = segment_force_volume(c1, f1)

    fus = run_forceseg_fusion({"A": r1.labels, "B": r1.labels}, f1.maps["modulus_dmt_gpa"], anchor_key="A")
    assert fus["unanimous_bulk_pct"] == 100.0
    assert fus["consensus_labels"].shape == (24, 24)

    met = extract_polymer_droplet_and_interphase_metrology(
        c1, f1, r1.labels == 1, r1.probabilities[:, :, 1]
    )
    assert met["pixel_size_nm"] > 0 and met["interphase_width_15_85_nm"] > 0

    topo = estimate_k_persistent_homology(f1, n_landmarks=24)
    assert 1 <= topo["k_topological_H0"] <= 6

    st = run_streaming_early_stopping(c1, f1, ref_k=2, row_step=8)
    assert st["total_rows"] == 24 and len(st["history"]) >= 2
