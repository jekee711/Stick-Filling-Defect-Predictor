"""실행 환경 자가 진단 — ``stick-defect doctor``.

"안 켜진다"의 원인은 대개 코드가 아니라 환경이다. 이 모듈은 서버를 띄우기 전에
막힐 수 있는 지점을 순서대로 점검하고, **무엇을 어떻게 고치면 되는지**를
한국어로 알려 준다.

점검 항목
---------
1. 파이썬 버전
2. 필수 패키지 설치 여부 (없으면 설치 명령을 그대로 출력)
3. 작업 디렉터리 — ``python -m`` 은 저장소 루트에서만 동작한다
4. Three.js 동봉 파일 (CDN 을 쓰지 않으므로 없으면 뷰어가 빈 화면이 된다)
5. 규칙셋 YAML
6. 데이터셋 (없어도 동작하지만 LT 사례 불러오기가 비활성화된다)
7. 포트 점유 여부
"""

from __future__ import annotations

import importlib
import os
import socket
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

__all__ = ["Check", "run_checks", "format_report", "port_available"]

#: (모듈 이름, pip 패키지 이름, 필수 여부)
REQUIRED_PACKAGES: Tuple[Tuple[str, str, bool], ...] = (
    ("numpy", "numpy", True),
    ("scipy", "scipy", True),
    ("openpyxl", "openpyxl", True),
    ("yaml", "PyYAML", True),
    ("fastapi", "fastapi", True),
    ("uvicorn", "uvicorn", True),
    ("pydantic", "pydantic", True),
    ("matplotlib", "matplotlib", False),   # CLI 그림 저장에만 필요
    ("pandas", "pandas", False),
)

MIN_PYTHON = (3, 10)


@dataclass(frozen=True)
class Check:
    """점검 항목 1 개의 결과."""

    name: str
    ok: bool
    detail: str
    fix: str = ""
    fatal: bool = True

    @property
    def mark(self) -> str:
        """표시용 기호."""
        if self.ok:
            return "✓"
        return "✗" if self.fatal else "!"


def port_available(host: str, port: int) -> bool:
    """해당 주소·포트에 바인딩할 수 있는지 확인한다."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _package_dir() -> str:
    """설치된 패키지 디렉터리."""
    return os.path.dirname(os.path.abspath(__file__))


def run_checks(dataset_path: str, host: str = "127.0.0.1", port: int = 8000) -> List[Check]:
    """환경을 점검하고 결과 목록을 돌려준다."""
    checks: List[Check] = []
    py = sys.version_info

    checks.append(Check(
        name="파이썬 버전",
        ok=py >= MIN_PYTHON,
        detail=f"{py.major}.{py.minor}.{py.micro} ({sys.executable})",
        fix=f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]} 이상이 필요합니다. "
            f"python3.11 -m pip install -e . 처럼 상위 버전을 지정해 설치하세요.",
    ))

    missing_required: List[str] = []
    missing_optional: List[str] = []
    for module, package, required in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", getattr(mod, "VERSION", "?"))
            checks.append(Check(f"패키지 {package}", True, str(version), fatal=required))
        except Exception as exc:  # noqa: BLE001 - 원인을 그대로 보여 준다
            (missing_required if required else missing_optional).append(package)
            checks.append(Check(
                name=f"패키지 {package}", ok=False, detail=f"임포트 실패: {exc}",
                fix=f"pip install {package}", fatal=required))

    if missing_required:
        checks.append(Check(
            name="필수 패키지 일괄 설치", ok=False,
            detail=f"{len(missing_required)} 개 누락: {', '.join(missing_required)}",
            fix="pip install -r requirements.txt      (또는)  pip install -e ."))

    ui_dir = os.path.join(os.path.dirname(_package_dir()), "ui")
    three = os.path.join(ui_dir, "static", "vendor", "three.module.js")
    three_ok = os.path.exists(three) and os.path.getsize(three) > 500_000
    checks.append(Check(
        name="Three.js 동봉 파일", ok=three_ok,
        detail=(f"{three} ({os.path.getsize(three):,} bytes)" if os.path.exists(three)
                else f"없음: {three}"),
        fix="저장소를 다시 clone 하세요. CDN 을 쓰지 않으므로 이 파일이 없으면 "
            "뷰어가 빈 화면이 됩니다. (pip install 한 경우 저장소 루트에서 실행해야 합니다)",
    ))

    index_ok = os.path.exists(os.path.join(ui_dir, "index.html"))
    checks.append(Check(
        name="뷰어 index.html", ok=index_ok,
        detail=os.path.join(ui_dir, "index.html"),
        fix="저장소 루트에서 실행하고 있는지 확인하세요."))

    rules = os.path.join(_package_dir(), "rules", "rules.yaml")
    checks.append(Check(
        name="규칙셋 rules.yaml", ok=os.path.exists(rules), detail=rules,
        fix="패키지가 손상되었습니다. 다시 설치하세요."))

    ds_ok = os.path.exists(dataset_path)
    checks.append(Check(
        name="데이터셋 (선택)", ok=ds_ok,
        detail=(os.path.abspath(dataset_path) if ds_ok
                else f"없음: {os.path.abspath(dataset_path)}"),
        fix="사내 데이터는 저장소에 포함되지 않습니다. 원본 엑셀을 위 경로에 두세요. "
            "없어도 물리 계산·규칙 진단·역설계·뷰어는 모두 동작하며, "
            "'실측 LT 사례 불러오기'만 비활성화됩니다.",
        fatal=False))

    free = port_available(host, port)
    checks.append(Check(
        name=f"포트 {host}:{port}", ok=free,
        detail="사용 가능" if free else "이미 사용 중",
        fix=f"다른 포트를 쓰세요:  stick-defect serve --port {port + 1}"))

    return checks


def format_report(checks: List[Check], host: str = "127.0.0.1", port: int = 8000) -> str:
    """점검 결과를 사람이 읽는 보고서로 만든다."""
    width = max(len(c.name) for c in checks) + 2
    lines = ["=" * 78, "실행 환경 진단", "=" * 78, ""]
    for c in checks:
        lines.append(f"  {c.mark} {c.name.ljust(width)} {c.detail}")
        if not c.ok and c.fix:
            for part in c.fix.split("      "):
                lines.append(f"      → {part.strip()}")
    fatal = [c for c in checks if not c.ok and c.fatal]
    warn = [c for c in checks if not c.ok and not c.fatal]
    lines.append("")
    if fatal:
        lines.append(f"■ 실행 불가 — 위 ✗ 항목 {len(fatal)} 개를 먼저 해결하세요.")
    else:
        lines.append("■ 실행 가능합니다.")
        lines.append(f"    stick-defect serve --port {port}")
        lines.append(f"    또는  python -m stick_defect_predictor.cli serve --port {port}")
        lines.append(f"    브라우저에서  http://{host}:{port}/")
        if warn:
            lines.append(f"    (경고 {len(warn)} 개는 선택 항목이라 없어도 동작합니다)")
    lines.append("=" * 78)
    return "\n".join(lines)
