"""3D 뷰어 정적 자산 테스트.

브라우저 동작은 Playwright 로 수동 확인했고, 여기서는 **오프라인·무빌드 제약**이
코드에 지켜지고 있는지를 기계적으로 고정한다. 이 제약이 깨지면 사내망에서
프로젝트가 통째로 멈추므로 테스트로 막는다.
"""

from __future__ import annotations

import os
import re

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_UI = os.path.join(_ROOT, "ui")


def _read(*parts: str) -> str:
    with open(os.path.join(_UI, *parts), encoding="utf-8") as fh:
        return fh.read()


class TestOfflineConstraint:
    """CDN·원격 API·외부 폰트 금지."""

    FILES = [("index.html",), ("static", "app.js"), ("static", "viewer.js"),
             ("static", "app.css")]

    @pytest.mark.parametrize("parts", FILES)
    def test_no_remote_urls(self, parts):
        text = _read(*parts)
        # data: URI 는 외부 요청이 아니므로 허용한다.
        urls = re.findall(r"https?://[^\s\"'()]+", text)
        allowed = ("http://www.w3.org/",)          # SVG 네임스페이스
        offenders = [u for u in urls if not u.startswith(allowed)]
        assert not offenders, f"외부 URL 발견: {offenders}"

    @pytest.mark.parametrize("parts", FILES)
    def test_no_cdn_hosts(self, parts):
        text = _read(*parts).lower()
        for host in ("cdn.", "unpkg", "jsdelivr", "cdnjs", "fonts.googleapis",
                     "fonts.gstatic", "skypack", "esm.sh"):
            assert host not in text, f"{host} 참조 발견"

    def test_three_is_vendored(self):
        path = os.path.join(_UI, "static", "vendor", "three.module.js")
        assert os.path.exists(path)
        assert os.path.getsize(path) > 500_000
        with open(path, encoding="utf-8") as fh:
            assert "REVISION" in fh.read(2000)

    def test_orbit_controls_is_vendored(self):
        assert os.path.exists(os.path.join(_UI, "static", "vendor", "OrbitControls.js"))

    def test_three_license_is_included(self):
        path = os.path.join(_UI, "static", "vendor", "THREE_LICENSE")
        assert os.path.exists(path)
        with open(path, encoding="utf-8") as fh:
            assert "MIT" in fh.read()

    def test_import_map_points_at_vendor(self):
        html = _read("index.html")
        assert '"three": "./static/vendor/three.module.js"' in html
        assert "three/addons/controls/OrbitControls.js" in html

    def test_no_build_toolchain(self):
        """npm/webpack/Vite 없이 HTML 1 개 + ES 모듈 몇 개로 끝나는 구조."""
        for name in ("package.json", "webpack.config.js", "vite.config.js",
                     "rollup.config.js", "node_modules"):
            assert not os.path.exists(os.path.join(_ROOT, name)), name
        scripts = [f for f in os.listdir(os.path.join(_UI, "static")) if f.endswith(".js")]
        assert sorted(scripts) == ["app.js", "viewer.js"]

    def test_system_fonts_only(self):
        css = _read("static", "app.css")
        assert "@import" not in css and "@font-face" not in css


class TestViewerRequirements:
    """프로젝트 사양이 명시한 뷰어 요구사항이 코드에 있는가."""

    def test_translucent_body_and_internal_void(self):
        js = _read("static", "viewer.js")
        assert "transparent: true" in js
        assert "_buildVoids" in js

    def test_void_volume_is_preserved_not_exaggerated(self):
        """공극 크기를 부피에서 역산한다 — 눈에 잘 보이게 부풀리지 않는다."""
        js = _read("static", "viewer.js")
        assert "Math.sqrt" in js and "Math.PI" in js

    def test_section_view_toggle(self):
        assert "btn-section" in _read("index.html")
        assert "clippingPlanes" in _read("static", "viewer.js")

    def test_solidification_animation(self):
        js = _read("static", "viewer.js")
        assert "_frontRadiusAt" in js and "meltCore" in js and "solidShell" in js
        assert "btn-play" in _read("index.html")

    def test_orbit_controls_used(self):
        assert "new OrbitControls" in _read("static", "viewer.js")

    def test_sliders_trigger_recalculation(self):
        js = _read("static", "app.js")
        assert "addEventListener('input'" in js and "recalc" in js

    def test_labels_accompany_colours(self):
        """안전/위험을 색만으로 구분하지 않는다."""
        js = _read("static", "app.js")
        assert "p.label" in js                       # 격자 표에 '안전'/'위험' 텍스트
        assert "renderLegend" in js                  # 범례
        assert "얼굴면 / 주황 링 = 충전구" in js      # 축 방향도 텍스트로 명시

    def test_observed_band_overlay_for_comparison(self):
        """실물 절단면과 비교할 수 있게 LT 관측 구간을 겹쳐 보여 준다."""
        assert "_buildObserved" in _read("static", "viewer.js")
        assert "show-obs" in _read("index.html")

    def test_core_pin_exclusion_is_visible_to_user(self):
        assert "임심부는 담당자 지정으로" in _read("index.html")

    def test_validation_caveat_is_shown(self):
        """LOO 판별력 한계를 화면에서도 알린다."""
        assert "단독 근거로 쓰지 마세요" in _read("static", "app.js")


class TestDiagnostics:
    """``doctor`` 가 실제로 문제를 잡아내는지 — '안 켜진다' 를 줄이는 것이 목적이다."""

    def test_all_checks_pass_in_this_environment(self):
        from stick_defect_predictor.data import DEFAULT_DATASET_PATH
        from stick_defect_predictor.diagnostics import run_checks
        checks = run_checks(DEFAULT_DATASET_PATH)
        fatal = [c for c in checks if not c.ok and c.fatal]
        assert not fatal, [f"{c.name}: {c.detail}" for c in fatal]

    def test_missing_dataset_is_not_fatal(self, tmp_path):
        """데이터셋이 없어도 프로그램은 실행되어야 한다."""
        from stick_defect_predictor.diagnostics import run_checks
        checks = run_checks(str(tmp_path / "없는파일.xlsx"))
        ds = next(c for c in checks if c.name.startswith("데이터셋"))
        assert not ds.ok and not ds.fatal
        assert not [c for c in checks if not c.ok and c.fatal]

    def test_busy_port_is_detected(self):
        import socket
        from stick_defect_predictor.diagnostics import port_available
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            assert not port_available("127.0.0.1", port)
        assert port_available("127.0.0.1", port)

    def test_report_tells_how_to_fix(self, tmp_path):
        from stick_defect_predictor.diagnostics import format_report, run_checks
        text = format_report(run_checks(str(tmp_path / "x.xlsx")))
        assert "실행 가능합니다" in text and "stick-defect serve" in text

    def test_entry_point_is_declared(self):
        """설치 후 아무 디렉터리에서나 실행할 수 있어야 한다."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as fh:
            toml = fh.read()
        assert 'stick-defect = "stick_defect_predictor.cli:main"' in toml
        assert 'requires-python = ">=3.10"' in toml
