"""데이터 계층 — 엑셀 데이터셋 로딩, 도메인 스키마, 원문 파싱, 기하 추정.

이 패키지는 pandas / FastAPI 에 의존하지 않으며, 상위 계층(rules·physics·
inverse·api)이 공통으로 임포트하는 유일한 데이터 진입점이다.
"""

from .loader import DEFAULT_DATASET_PATH, load_dataset
from .schema import (
    AxialZone,
    ContainerSpec,
    CorePin,
    Dataset,
    DatasetIntegrity,
    DefectObservation,
    DefectOutcome,
    DefectType,
    FillMethod,
    Formulation,
    Material,
    PinholeObservation,
    ProcessConditions,
    Series,
    StickGeometry,
    TrialRecord,
    ValueSource,
    WaxComponent,
    WaxComposition,
    defect_counts,
)

__all__ = [
    "DEFAULT_DATASET_PATH", "load_dataset",
    "AxialZone", "ContainerSpec", "CorePin", "Dataset", "DatasetIntegrity",
    "DefectObservation", "DefectOutcome", "DefectType", "FillMethod", "Formulation",
    "Material", "PinholeObservation", "ProcessConditions", "Series", "StickGeometry",
    "TrialRecord", "ValueSource", "WaxComponent", "WaxComposition", "defect_counts",
]
