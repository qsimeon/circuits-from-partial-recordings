"""Regression checks for corrected figure data and coverage classification."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "theory"))
from experiments.analysis import _oracle_summary, error_decomposition, projected_error_decomposition
from coverage_modrank import cover_deficiency


def test_oracle_summary_uses_saved_intervals_in_gain_order():
    entries = []
    for gain in (1.0, 0.0):
        columns = {key: [gain + i, gain + i + 2]
                   for i, key in enumerate(("oracle_distance", "estimate_distance", "optimized_distance"))}
        entries.append({"config": {"stim_gain": gain}, "distances": pd.DataFrame(columns),
                        "confidence_intervals": {key: {"low": -3 + gain, "high": 9 + gain}
                                                 for key in columns}})
    gains, medians, intervals = _oracle_summary(entries)
    np.testing.assert_array_equal(gains, [0, 1])
    np.testing.assert_array_equal(medians[0], [1, 2])
    np.testing.assert_array_equal(intervals[0][0], [-3, -2])
    np.testing.assert_array_equal(intervals[0][1], [9, 10])


def test_decomposition_uses_aligned_input_and_satisfies_unprojected_identity():
    w = np.array([[0, .4], [.2, 0]])
    x = np.array([[2, .3], [.3, 1]])
    phix = .8 * x
    bx = np.array([[.1, .2], [.3, .4]])
    estimate = {"true_W": w, "cov_x": x, "cov_phix": phix, "cov_bx": bx}
    mismatch, input_error = error_decomposition(estimate)
    np.testing.assert_allclose(input_error, bx @ np.linalg.inv(x))
    np.testing.assert_allclose(mismatch + input_error,
                               (w @ phix + bx) @ np.linalg.inv(x) - w)
    np.testing.assert_array_equal(estimate["cov_bx"], bx)


def test_coverage_counts_every_unlabeled_graph_once():
    spec = importlib.util.spec_from_file_location("plot_coverage", ROOT / "theory/plot_coverage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = module.coverage_counts(3)
    assert [row["patterns"] for row in rows] == [1, 1, 1, 1]
    assert [row["fraction"] for row in rows] == [1, 1, 1, 0]
    assert cover_deficiency(8, [(i, j) for i in range(2) for j in range(2, 8)]) == 4


def test_misregistration_figure_has_column_size(tmp_path):
    from experiments.run_misregistration import make_figure
    output = tmp_path / "misregistration.pdf"
    make_figure(ROOT / "experiments/results/E9_misregistration.json", output)
    assert b"/MediaBox [ 0 0 396 187.2 ]" in output.read_bytes()


def test_masked_session_decomposition_includes_pooling_and_projection():
    from experiments.core import estimate_connectivity_weights

    rng = np.random.default_rng(163)
    w = np.array([[0, .5, .2], [.3, 0, .4], [.2, .1, 0]])
    sessions = {}
    masks = ([1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1])
    for i, mask in enumerate(masks):
        inputs = rng.normal(scale=0.9, size=(40, 3))
        activity = np.zeros_like(inputs)
        for t in range(1, len(activity)):
            activity[t] = w @ np.tanh(activity[t - 1]) + inputs[t]
        sessions[f"session{i}"] = {
            "connection_weights": w, "adjacency_matrix": w > 0,
            "nonlinearity": np.tanh, "measured_nodes_mask": np.array(mask),
            "activity_data": activity, "total_input_matrix": inputs,
        }
    estimate = estimate_connectivity_weights(3, sessions)
    mismatch, input_error, pooling, projection = projected_error_decomposition(estimate)
    assert np.linalg.norm(pooling) > 1e-4
    assert np.linalg.norm(projection) > 1e-4
    np.testing.assert_allclose(mismatch + input_error + pooling + projection,
                               estimate["approx_W"] - w, atol=1e-12)
    for session in sessions.values():
        session["measured_nodes_mask"] = np.ones(3)
    full = estimate_connectivity_weights(3, sessions)
    full_terms = projected_error_decomposition(full)
    assert np.linalg.norm(full_terms[2]) < 1e-12
    np.testing.assert_allclose(sum(full_terms), full["approx_W"] - w, atol=1e-12)


def test_all_figure_entrypoint_uses_aligned_oracle_and_only_included_outputs(monkeypatch):
    from scripts import generate_all_figures as module

    calls = []
    def fake_load(path):
        calls.append(("load", str(path)))
        return str(path)
    monkeypatch.setattr(module, "load_results", fake_load)
    for name in ("generate_problem_schematic", "plot_operating_regime", "plot_granger_compact",
                 "plot_granger_comparison", "plot_robustness_oracle", "plot_oracle_crossover",
                 "generate_fig9_dynamics", "plot_misregistration", "plot_coverage"):
        monkeypatch.setattr(module, name, lambda *args, name=name: calls.append((name, args)))
    module.main()
    loaded = [path for kind, path in calls if kind == "load"]
    assert "experiments/results/E6_oracle_crossover.json" in loaded
    generated = [args[-1].name for kind, args in calls if kind != "load"]
    assert generated == ["fig1_problem_schematic.pdf", "fig2_operating_regime.pdf",
                         "fig3_granger_compact.pdf", "fig3_granger_refinement.pdf",
                         "fig4_robustness_oracle.pdf", "fig7_oracle_comparison.pdf",
                         "fig9_dynamics.pdf", "fig10_misreg.pdf", "fig11_coverage.pdf"]


def test_dynamics_component_labels_remain_legible_and_unclipped_at_page_width(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox
    from scripts import generate_all_figures as module

    save_figure = module.save_sized_figure

    def check_labels(output_path, size_points):
        figure = plt.gcf()
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        axis = next(ax for ax in figure.axes if ax.get_title().startswith("(E)"))
        labels = axis.get_xticklabels()
        annotations = axis.texts
        scale = 396 / size_points[0]
        assert [label.get_text() for label in labels] == ["Model", "Input", "Pooling", "Projection", "Total"]
        assert all(label.get_fontsize() * scale >= 7 for label in [*labels, *annotations])
        boxes = [label.get_window_extent(renderer) for label in labels]
        assert all(not a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        value_boxes = [annotation.get_window_extent(renderer) for annotation in annotations]
        assert all(not a.overlaps(b) for i, a in enumerate(value_boxes) for b in value_boxes[i + 1:])
        assert all(not box.overlaps(axis.title.get_window_extent(renderer)) for box in value_boxes)
        tight = figure.get_tightbbox(renderer)
        width, height = (dimension / 72 for dimension in size_points)
        crop = Bbox.from_bounds((tight.x0 + tight.x1 - width) / 2,
                                (tight.y0 + tight.y1 - height) / 2, width, height)
        crop = crop.transformed(figure.dpi_scale_trans)
        assert all(crop.contains(box.x0, box.y0) and crop.contains(box.x1, box.y1) for box in boxes)
        save_figure(output_path, size_points)

    monkeypatch.setattr(module, "save_sized_figure", check_labels)
    module.generate_fig9_dynamics(tmp_path / "dynamics.pdf")
