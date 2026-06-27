import os
import sys

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from main import run_pipeline
from src.models import get_classifiers


def test_run_pipeline_with_synthetic_data(tmp_path):
    output_dir = tmp_path / "outputs"
    os.makedirs(output_dir, exist_ok=True)

    original_cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        summary_df, fitted_models = run_pipeline(data_path=None, fast_mode=True)
    finally:
        os.chdir(original_cwd)

    assert not summary_df.empty
    assert "KNN" in fitted_models or "Random Forest" in fitted_models
    assert os.path.exists(os.path.join(ROOT, "outputs", "report.csv"))


def test_fast_mode_skips_slow_models():
    classifiers = get_classifiers(include_slow_models=False)

    assert "SVM" not in classifiers
    assert "KNN" not in classifiers
    assert "Random Forest" in classifiers
