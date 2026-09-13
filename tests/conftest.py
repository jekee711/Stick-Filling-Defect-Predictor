"""pytest 공용 픽스처.

사내 처방 데이터(엑셀)는 DRM 대상이라 리포지토리에 포함하지 않는다. 따라서
데이터셋이 필요한 테스트는 파일이 없으면 자동으로 skip 된다. 파서·기하 등
순수 로직 테스트는 데이터 없이도 항상 실행된다.
"""

from __future__ import annotations

import os

import pytest

from stick_defect_predictor.data import DEFAULT_DATASET_PATH, load_dataset

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(_ROOT, DEFAULT_DATASET_PATH)


@pytest.fixture(scope="session")
def dataset():
    """실제 LT 데이터셋. 파일이 없으면 테스트를 건너뛴다."""
    if not os.path.exists(DATASET_PATH):
        pytest.skip(f"데이터셋 없음: {DATASET_PATH} (사내 데이터는 커밋하지 않음)")
    return load_dataset(DATASET_PATH)
