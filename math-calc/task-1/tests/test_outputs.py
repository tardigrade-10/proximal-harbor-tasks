from pathlib import Path


def test_answer_file_exists():
    answer_path = Path("/app/answer.txt")

    assert answer_path.exists(), f"File {answer_path} does not exist"


def test_answer_file_contents():
    answer_path = Path("/app/answer.txt")

    answer = answer_path.read_text().strip()
    expected_answer = "Z=2470"

    answer_var, answer_int = answer.split("=")
    answer_int = answer_int.strip()
    try:
        answer_int = int(answer_int)
    except ValueError:
        raise ValueError(f"Answer integer is '{answer_int}', expected an integer")

    expected_answer_var, expected_answer_int = expected_answer.split("=")
    expected_answer_int = expected_answer_int.strip()
    expected_answer_int = int(expected_answer_int)

    assert answer_var == expected_answer_var, (
        f"Answer variable is '{answer_var}', expected '{expected_answer_var}'"
    )

    assert answer_int == expected_answer_int, (
        f"Answer integer is '{answer_int}', expected '{expected_answer_int}'"
    )
