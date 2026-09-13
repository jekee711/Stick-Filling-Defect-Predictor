"""명령행 진입점.

단계별 검수를 CLI 로만 수행할 수 있게 한다 (3 단계까지는 UI 없이 CLI·matplotlib 만 사용).

사용 예
-------
.. code-block:: console

    python -m stick_defect_predictor.cli data
    python -m stick_defect_predictor.cli data --path data/raw/선스틱_LT_결함예측_데이터셋.xlsx
"""

from __future__ import annotations

import argparse
import sys

from .data import DEFAULT_DATASET_PATH, load_dataset
from .data.report import format_dataset_report
from .rules.report import format_rules_report, run_backtest
from .rules.ruleset import DEFAULT_RULES_PATH, RuleSetError, load_ruleset


def _cmd_data(args: argparse.Namespace) -> int:
    """``data`` 서브커맨드 — 데이터셋을 읽어 검수 보고서를 출력한다."""
    ds = load_dataset(args.path)
    print(format_dataset_report(ds))
    return 0 if ds.integrity.ok else 1


def _cmd_rules(args: argparse.Namespace) -> int:
    """``rules`` 서브커맨드 — Layer 1 규칙 엔진 백테스트 보고서를 출력한다."""
    try:
        ruleset = load_ruleset(args.rules)
    except RuleSetError as exc:
        print(f"규칙셋 오류: {exc}", file=sys.stderr)
        return 2
    from .rules.engine import RuleEngine

    bt = run_backtest(load_dataset(args.path), RuleEngine(ruleset))
    print(format_rules_report(bt, evidence_keys=args.evidence))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI 파서를 만든다."""
    p = argparse.ArgumentParser(
        prog="stick-defect-predictor",
        description="선스틱 충진 결함 예측 및 용기 형상 설계 (완전 오프라인)")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="1 단계: 데이터셋 로딩 결과 검수 표 출력")
    d.add_argument("--path", default=DEFAULT_DATASET_PATH, help="엑셀 데이터셋 경로")
    d.set_defaults(func=_cmd_data)

    r = sub.add_parser("rules", help="2 단계: Layer 1 규칙 엔진 백테스트 (예측 vs 실제)")
    r.add_argument("--path", default=DEFAULT_DATASET_PATH, help="엑셀 데이터셋 경로")
    r.add_argument("--rules", default=DEFAULT_RULES_PATH, help="규칙셋 YAML 경로")
    r.add_argument("--evidence", nargs="*", default=["2026-0006", "2025-0053"],
                   help="판정 근거 전문을 출력할 L/T 번호")
    r.set_defaults(func=_cmd_rules)

    return p


def main(argv=None) -> int:
    """CLI 메인."""
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
