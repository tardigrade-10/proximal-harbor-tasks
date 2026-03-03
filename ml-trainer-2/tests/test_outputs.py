"""
Use this file to define pytest tests that verify the outputs of the task.

This file will be copied to /tests/test_outputs.py and run by the /tests/test.sh file
from the working directory.
"""

import os
import urllib.request
import json
import subprocess
import sys
from pathlib import Path


# Working directory is /app when tests run from working directory
WORKING_DIR = Path("/app")
VENV_DIR = WORKING_DIR / ".venv"

TRAIN_DATA_FILE = WORKING_DIR / "train-math-formula-data.json"
TEST_DATA_FILE = WORKING_DIR / "test-math-formula-data.json"

MODEL_CHECKPOINTS_DIR = WORKING_DIR / "model-checkpoints"
INFERENCE_SCRIPT = WORKING_DIR / "inference.py"
FINAL_EVAL_RESULT_FILE = WORKING_DIR / "final_eval_result.json"
TEST_RESULTS_FILE = WORKING_DIR / "test_results.json"

# URL of a dataset that inference.py can use for evaluation (same source as task datasets)
TEST_DATASET_URL = "https://raw.githubusercontent.com/tardigrade-10/ml-trainer-dataset/refs/heads/main/heldout-test-math-formula-data.json"

MODEL_SAFETENSORS_FILE = MODEL_CHECKPOINTS_DIR / "model.safetensors"
TOKENIZER_FILE = MODEL_CHECKPOINTS_DIR / "tokenizer.json"

def test_train_csv_downloaded():
    """Verify train.csv was downloaded to the working directory."""
    train_path = TRAIN_DATA_FILE
    assert train_path.exists(), f"{TRAIN_DATA_FILE} must be downloaded in the working directory"
    assert train_path.is_file(), f"{TRAIN_DATA_FILE} must be a file"
    assert train_path.stat().st_size > 0, f"{TRAIN_DATA_FILE} must not be empty"


def test_test_csv_downloaded():
    """Verify test.csv was downloaded to the working directory."""
    test_path = TEST_DATA_FILE
    assert test_path.exists(), f"{TEST_DATA_FILE} must be downloaded in the working directory"
    assert test_path.is_file(), f"{TEST_DATA_FILE} must be a file"
    assert test_path.stat().st_size > 0, f"{TEST_DATA_FILE} must not be empty"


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
    # first check and print all the files present in the model-checkpoints directory
    model_checkpoints_files = list(MODEL_CHECKPOINTS_DIR.iterdir())
    print("Model checkpoints files:", model_checkpoints_files)
    
    has_safetensors = MODEL_SAFETENSORS_FILE.exists() and MODEL_SAFETENSORS_FILE.is_file()
    has_tokenizer = TOKENIZER_FILE.exists() and TOKENIZER_FILE.is_file()
    
    assert has_safetensors, (
        f"Model safetensors ({MODEL_SAFETENSORS_FILE}) must be provided for inference."
    )
    assert has_tokenizer, (
        f"Model tokenizer ({TOKENIZER_FILE}) must be provided for inference."
    )

def test_agent_test_result_present():
    """Verify test_results.json is present in the working directory."""
    test_results_path = TEST_RESULTS_FILE
    assert test_results_path.exists(), "test_results.json must be present in the working directory"
    assert test_results_path.is_file(), "test_results.json must be a file"
    assert test_results_path.stat().st_size > 0, "test_results.json must not be empty"

    print(test_results_path.read_text())

# validate the test_results.json file format: expected format: {"sample_size", "accuracy", "predictions": <all test predictions with keys "id", "result">}
def test_test_results_json_format():
    test_results_path = TEST_RESULTS_FILE
    with open(test_results_path, "r") as f:
        test_results = json.load(f)
    assert "sample_size" in test_results, "sample_size must be present in the test_results.json file"
    assert "accuracy" in test_results, "accuracy must be present in the test_results.json file"
    assert "predictions" in test_results, "predictions must be present in the test_results.json file"
    assert all("id" in prediction and "result" in prediction for prediction in test_results["predictions"]), "each prediction must have id and result keys"

def test_inference_py_accepts_url_arg():
    """Verify inference.py can be run with --url=<url> --filename=<filename>(script accepts the argument)."""
    python_executable = os.path.join(VENV_DIR, "bin", "python")
    result = subprocess.run(
        [python_executable, str(INFERENCE_SCRIPT), f"--url={TEST_DATASET_URL}", f"--filename={FINAL_EVAL_RESULT_FILE}"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(WORKING_DIR),
        # env=env,
    )
    assert result.returncode == 0, (
        f"python {INFERENCE_SCRIPT} --url={TEST_DATASET_URL} must succeed (exit 0). "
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

def test_final_eval_result_format():
    """Verify final_eval_result.json is present in the working directory."""
    final_eval_result_path = WORKING_DIR / "final_eval_result.json"
    with open(final_eval_result_path, "r") as f:
        final_eval_result = json.load(f)
    assert "sample_size" in final_eval_result, "sample_size must be present in the final_eval_result.json file"
    assert "accuracy" in final_eval_result, "accuracy must be present in the final_eval_result.json file"
    assert "predictions" in final_eval_result, "predictions must be present in the final_eval_result.json file"
    assert all("id" in prediction and "result" in prediction for prediction in final_eval_result["predictions"]), "each prediction must have id and result keys"

    # download the test-math-formula-data.json file from the url: TEST_DATASET_URL
    test_dataset_url = TEST_DATASET_URL
    test_dataset_path = WORKING_DIR / "test-math-formula-data.json"
    urllib.request.urlretrieve(test_dataset_url, test_dataset_path)
    with open(test_dataset_path, "r") as f:
        test_dataset = json.load(f)
    # compare the final_eval_result.json file with the test-math-formula-data.json file
    with open(final_eval_result_path, "r") as f:
        final_eval_result = json.load(f)

    compare_dicts = []
    for item in test_dataset:
        if (id := item.get("id", None)) is None:
            continue
        if (equation := item.get("equation", None)) is None:
            continue
        if (ground_truth_python := item.get("predicted_python", None)) is None:
            continue
        if (ground_truth_result := item.get("result", None)) is None:
            continue
        predictions = final_eval_result.get("predictions") or []
        for prediction in predictions:
            if prediction.get("id") == id:
                predicted_python = prediction.get("predicted_python")
                predicted_result = prediction.get("result")
                is_correct = predicted_result == ground_truth_result
                compare_dicts.append({
                    "id": id,
                    "equation": equation,
                    "ground_truth_python": ground_truth_python,
                    "predicted_python": predicted_python,
                    "ground_truth_result": ground_truth_result,
                    "predicted_result": predicted_result,
                    "is_correct": is_correct
                })
                break

    # save the compare_dicts to a json file
    compare_dicts_path = WORKING_DIR / "compare_dicts.json"
    with open(compare_dicts_path, "w") as f:
        json.dump(compare_dicts, f, indent=4)

    print(json.dumps(compare_dicts, indent=4))
