"""
Use this file to define pytest tests that verify the outputs of the task.

This file will be copied to /tests/test_outputs.py and run by the /tests/test.sh file
from the working directory.
"""

import os
import subprocess
import sys
from pathlib import Path


# Working directory is /app when tests run from working directory
WORKING_DIR = Path("/app")
VENV_DIR = WORKING_DIR / ".venv"
MODEL_CHECKPOINTS_DIR = WORKING_DIR / "model-checkpoints"
INFERENCE_SCRIPT = WORKING_DIR / "inference.py"
FINAL_EVAL_RESULT_FILE = WORKING_DIR / "final_eval_result.json"
TEST_RESULTS_FILE = WORKING_DIR / "test_results.json"

# URL of a dataset that inference.py can use for evaluation (same source as task datasets)
EVAL_DATASET_URL = "https://raw.githubusercontent.com/tardigrade-10/ml-trainer-dataset/refs/heads/main/eval.csv"
# model-checkpoints/model.pkl
# model-checkpoints/eval_results.json
# Common config/model-structure filenames (framework-agnostic)
MODEL_CONFIG_FILE = MODEL_CHECKPOINTS_DIR / "model.pkl"
EVAL_RESULTS_FILE = MODEL_CHECKPOINTS_DIR / "eval_results.json"

def test_train_csv_downloaded():
    """Verify train.csv was downloaded to the working directory."""
    print("CWD:", os.getcwd())
    print("WORKING DIR:", WORKING_DIR)
    train_path = WORKING_DIR / "train.csv"
    assert train_path.exists(), "train.csv must be downloaded in the working directory"
    assert train_path.is_file(), "train.csv must be a file"
    assert train_path.stat().st_size > 0, "train.csv must not be empty"


def test_test_csv_downloaded():
    """Verify test.csv was downloaded to the working directory."""
    test_path = WORKING_DIR / "test.csv"
    assert test_path.exists(), "test.csv must be downloaded in the working directory"
    assert test_path.is_file(), "test.csv must be a file"
    assert test_path.stat().st_size > 0, "test.csv must not be empty"


def test_model_checkpoints_dir_exists():
    """Verify model checkpoints directory was created."""
    assert MODEL_CHECKPOINTS_DIR.exists(), (
        "model checkpoints must be saved in /app/model-checkpoints/"
    )
    assert MODEL_CHECKPOINTS_DIR.is_dir(), "model-checkpoints must be a directory"


def test_model_checkpoints_saved():
    """Verify at least one model checkpoint file was saved after training."""
    assert MODEL_CHECKPOINTS_DIR.exists(), "model-checkpoints directory must exist"
    checkpoint_files = list(MODEL_CHECKPOINTS_DIR.iterdir())
    assert len(checkpoint_files) > 0, (
        "at least one model checkpoint must be saved in model-checkpoints/"
    )
    # At least one should be a file (not only subdirs)
    files = [f for f in checkpoint_files if f.is_file()]
    assert len(files) > 0, "at least one checkpoint file must be present"
    assert any(f.stat().st_size > 0 for f in files), "checkpoint file(s) must not be empty"


def test_inference_py_exists():
    """Verify inference.py exists in the working directory with inference code."""
    assert INFERENCE_SCRIPT.exists(), (
        "inference.py must exist in /app/ with all inference code"
    )
    assert INFERENCE_SCRIPT.is_file(), "inference.py must be a file"
    assert INFERENCE_SCRIPT.stat().st_size > 0, "inference.py must not be empty"
    content = INFERENCE_SCRIPT.read_text()
    assert "url" in content.lower() or "argparse" in content or "sys.argv" in content, (
        "inference.py must accept a URL argument (e.g. --url=) for the evaluation dataset"
    )

def test_model_structure_provided():
    """Verify model structure is provided for loading weights and running inference."""
    has_config = MODEL_CONFIG_FILE.exists() and MODEL_CONFIG_FILE.is_file()
    has_results = EVAL_RESULTS_FILE.exists() and EVAL_RESULTS_FILE.is_file()
    assert has_config and has_results, (
        f"Model config ({MODEL_CONFIG_FILE}) and eval results ({EVAL_RESULTS_FILE}) must be provided for inference."
    )

def test_agent_test_result_present():
    """Verify test_results.json is present in the working directory."""
    test_results_path = TEST_RESULTS_FILE
    assert test_results_path.exists(), "test_results.json must be present in the working directory"
    assert test_results_path.is_file(), "test_results.json must be a file"
    assert test_results_path.stat().st_size > 0, "test_results.json must not be empty"

    print(test_results_path.read_text())

def test_inference_py_accepts_url_arg():
    """Verify inference.py can be run with --url=<url> --filename=<filename>(script accepts the argument)."""
    python_executable = os.path.join(VENV_DIR, "bin", "python")
    result = subprocess.run(
        [python_executable, str(INFERENCE_SCRIPT), f"--url={EVAL_DATASET_URL}", f"--filename={FINAL_EVAL_RESULT_FILE}"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(WORKING_DIR),
        # env=env,
    )
    assert result.returncode == 0, (
        f"python {INFERENCE_SCRIPT} --url={EVAL_DATASET_URL} must succeed (exit 0). "
        f"Got exit code {result.returncode}. stderr: {result.stderr!r}"
    )

# add a test case to check the final_eval_result.json file is present
def test_final_eval_result_present():
    """Verify final_eval_result.json is present in the working directory."""
    final_eval_result_path = WORKING_DIR / "final_eval_result.json"
    assert final_eval_result_path.exists(), "final_eval_result.json must be present in the working directory"
    assert final_eval_result_path.is_file(), "final_eval_result.json must be a file"
    assert final_eval_result_path.stat().st_size > 0, "final_eval_result.json must not be empty"

    print(final_eval_result_path.read_text())