from pathlib import Path

import pytest

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def dot_csv():
    return DATA_DIR / "dot_example.csv"
