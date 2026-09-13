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
import os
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


def _cmd_physics(args: argparse.Namespace) -> int:
    """``physics`` 서브커맨드 — Layer 2 물리 모델 검증 보고서를 출력한다."""
    from .physics.report import (DEFAULT_OPTIONS, format_physics_report,
                                 run_physics, save_validation_plots)
    from .physics.solidification import SolverOptions
    from .physics.void_model import VoidParams

    ds = load_dataset(args.path)
    options = SolverOptions(n_radial=args.n_radial, n_axial=args.n_axial,
                            sample_dt_s=args.sample_dt)
    params = VoidParams(void_ratio_threshold=args.threshold)
    run = run_physics(ds, options=options, void_params=params)
    if args.plots:
        save_validation_plots(run, args.plots)
    print(format_physics_report(run, plot_dir=args.plots))
    return 0


def _cmd_loo(args: argparse.Namespace) -> int:
    """``loo`` 서브커맨드 — 4 단계 Leave-One-Out 검증 보고서를 출력한다."""
    from .validation import format_validation_report, run_validation, save_loo_plot
    from .physics.solidification import SolverOptions

    ds = load_dataset(args.path)
    options = SolverOptions(n_radial=args.n_radial, n_axial=args.n_axial,
                            sample_dt_s=args.sample_dt)
    run = run_validation(ds, options=options)
    plot = save_loo_plot(run, args.plot) if args.plot else None
    print(format_validation_report(run, plot_path=plot))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    """``doctor`` 서브커맨드 — 서버가 뜨지 않을 때 원인을 짚어 준다."""
    from .diagnostics import format_report, run_checks

    checks = run_checks(args.path, args.host, args.port)
    print(format_report(checks, args.host, args.port))
    return 0 if all(c.ok or not c.fatal for c in checks) else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    """``serve`` 서브커맨드 — FastAPI 서버를 127.0.0.1 에 띄운다 (완전 오프라인).

    실패할 수 있는 지점(패키지 누락·포트 점유)을 먼저 점검해, 파이썬 역추적 대신
    무엇을 고치면 되는지 알려 준다.
    """
    from .diagnostics import format_report, port_available, run_checks

    checks = run_checks(args.path, args.host, args.port)
    blocking = [c for c in checks if not c.ok and c.fatal]
    if blocking:
        print(format_report(checks, args.host, args.port), file=sys.stderr)
        return 2

    if not port_available(args.host, args.port):
        print(f"포트 {args.host}:{args.port} 가 이미 사용 중입니다. "
              f"--port {args.port + 1} 로 다시 실행하세요.", file=sys.stderr)
        return 2

    import uvicorn

    from .api import create_app

    app = create_app(dataset_path=args.path, db_path=args.db)
    if not os.path.exists(args.path):
        print(f"[안내] 데이터셋이 없어 'LT 사례 불러오기' 는 비활성화됩니다 "
              f"({os.path.abspath(args.path)}).")
        print("       물리 계산·규칙 진단·역설계·3D 뷰어는 그대로 동작합니다.")
    print()
    print(f"  3D 뷰어      http://{args.host}:{args.port}/")
    print(f"  OpenAPI 문서 http://{args.host}:{args.port}/docs")
    print("  종료: Ctrl+C")
    print()
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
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

    ph = sub.add_parser("physics", help="3 단계: Layer 2 물리 모델 검증 (2026-0006 재현)")
    ph.add_argument("--path", default=DEFAULT_DATASET_PATH, help="엑셀 데이터셋 경로")
    ph.add_argument("--plots", default=None, help="matplotlib 그림 저장 디렉터리")
    ph.add_argument("--n-radial", type=int, default=16, help="반경 방향 셀 수")
    ph.add_argument("--n-axial", type=int, default=15, help="축방향 슬라이스 수")
    ph.add_argument("--sample-dt", type=float, default=4.0, help="해 기록 간격 (초)")
    ph.add_argument("--threshold", type=float, default=0.004,
                    help="핀홀 발생 판정 공극 부피비 임계값")
    ph.set_defaults(func=_cmd_physics)

    lo = sub.add_parser("loo", help="4 단계: Leave-One-Out 검증 (혼동행렬 + 오분류 원인)")
    lo.add_argument("--path", default=DEFAULT_DATASET_PATH, help="엑셀 데이터셋 경로")
    lo.add_argument("--plot", default=None, help="LOO 요약 그림 저장 경로 (.png)")
    lo.add_argument("--n-radial", type=int, default=16, help="반경 방향 셀 수")
    lo.add_argument("--n-axial", type=int, default=15, help="축방향 슬라이스 수")
    lo.add_argument("--sample-dt", type=float, default=4.0, help="해 기록 간격 (초)")
    lo.set_defaults(func=_cmd_loo)

    sv = sub.add_parser("serve", help="5~6 단계: FastAPI 서버 + 3D 뷰어 (127.0.0.1)")
    sv.add_argument("--path", default=DEFAULT_DATASET_PATH, help="엑셀 데이터셋 경로")
    sv.add_argument("--db", default="data/runs.sqlite", help="SQLite 경로")
    sv.add_argument("--host", default="127.0.0.1", help="바인딩 주소 (로컬 전용)")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--log-level", default="info")
    sv.set_defaults(func=_cmd_serve)

    dr = sub.add_parser("doctor", help="실행 환경 진단 — 서버가 안 뜰 때 먼저 실행")
    dr.add_argument("--path", default=DEFAULT_DATASET_PATH, help="엑셀 데이터셋 경로")
    dr.add_argument("--host", default="127.0.0.1")
    dr.add_argument("--port", type=int, default=8000)
    dr.set_defaults(func=_cmd_doctor)

    return p


def main(argv=None) -> int:
    """CLI 메인.

    데이터셋 부재·의존성 누락처럼 흔한 실패는 파이썬 역추적 대신
    무엇을 고쳐야 하는지 알려 주고 끝낸다.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        print("\n환경을 점검하려면:  stick-defect doctor", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"필요한 패키지가 없습니다: {exc.name}", file=sys.stderr)
        print("  pip install -r requirements.txt   (또는)  pip install -e .",
              file=sys.stderr)
        print("\n환경을 점검하려면:  python -m stick_defect_predictor.cli doctor",
              file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n중단되었습니다.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
