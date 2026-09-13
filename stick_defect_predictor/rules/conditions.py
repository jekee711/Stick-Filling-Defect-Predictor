"""규칙 조건 DSL 평가기.

규칙은 YAML 에 선언형으로 기술되며, 조건은 다음 두 가지 노드로만 구성된다.

**논리 노드**
    ``{all: [...]}`` · ``{any: [...]}`` · ``{none: [...]}`` · ``{not: <node>}``

**리프 노드**
    ``{feature: <이름>, op: <연산>, value: <값>}``

평가 결과는 참/거짓만이 아니라 **평가 근거 문자열**을 함께 돌려준다.
"판정에는 반드시 근거를 출력한다"는 제약을 규칙 엔진 최하단에서부터 지키기 위함이며,
사용자는 "왜 이 규칙이 발동했는가"를 값 수준까지 되짚을 수 있다.

지원 연산
---------
``eq`` ``ne`` ``lt`` ``le`` ``gt`` ``ge`` ``in`` ``not_in``
``is_true`` ``is_false`` ``contains`` ``not_contains``
``between`` (``[하한, 상한]``, 양끝 포함) ``present`` ``missing``
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Tuple

__all__ = ["ConditionError", "evaluate", "collect_features", "OPERATORS"]


class ConditionError(ValueError):
    """조건 노드가 문법적으로 잘못되었을 때 발생한다."""


def _num(v: Any) -> float:
    """수치 비교용 변환. 비수치는 :class:`ConditionError`."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConditionError(f"수치 비교 대상이 아님: {v!r}")
    return float(v)


def _is_missing(v: Any) -> bool:
    """결측 판정 — ``None`` 과 NaN."""
    return v is None or (isinstance(v, float) and v != v)


#: 연산자 이름 → (평가 함수, 근거 문구 생성 함수)
OPERATORS: Dict[str, Tuple[Callable[[Any, Any], bool], str]] = {
    "eq": (lambda a, b: a == b, "=="),
    "ne": (lambda a, b: a != b, "!="),
    "lt": (lambda a, b: _num(a) < _num(b), "<"),
    "le": (lambda a, b: _num(a) <= _num(b), "<="),
    "gt": (lambda a, b: _num(a) > _num(b), ">"),
    "ge": (lambda a, b: _num(a) >= _num(b), ">="),
    "in": (lambda a, b: a in b, "∈"),
    "not_in": (lambda a, b: a not in b, "∉"),
    "is_true": (lambda a, b: bool(a) is True, "= 참"),
    "is_false": (lambda a, b: bool(a) is False, "= 거짓"),
    "contains": (lambda a, b: str(b) in str(a or ""), "에 포함"),
    "not_contains": (lambda a, b: str(b) not in str(a or ""), "에 미포함"),
    "between": (lambda a, b: _num(b[0]) <= _num(a) <= _num(b[1]), "∈ 구간"),
    "present": (lambda a, b: not _is_missing(a), "값 있음"),
    "missing": (lambda a, b: _is_missing(a), "값 없음"),
}

#: 값 인자를 요구하지 않는 연산
_NO_VALUE_OPS = {"is_true", "is_false", "present", "missing"}


def _fmt(v: Any) -> str:
    """근거 문구용 값 포맷."""
    if isinstance(v, bool):
        return "참" if v else "거짓"
    if _is_missing(v):
        return "미기재"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _eval_leaf(node: Mapping[str, Any], features: Mapping[str, Any]) -> Tuple[bool, str]:
    """리프 조건 하나를 평가한다."""
    name = node["feature"]
    op = node.get("op", "is_true")
    if op not in OPERATORS:
        raise ConditionError(f"알 수 없는 연산자: {op}")
    if name not in features:
        raise ConditionError(f"알 수 없는 특징: {name}")

    fn, symbol = OPERATORS[op]
    actual = features[name]
    expected = node.get("value")

    if op not in _NO_VALUE_OPS and "value" not in node:
        raise ConditionError(f"연산 '{op}' 에는 value 가 필요함 (feature={name})")

    # 결측값은 present/missing 외의 연산에서 항상 거짓으로 둔다.
    # 결측을 0 이나 빈 문자열로 취급하면 규칙이 조용히 오발동한다.
    if _is_missing(actual) and op not in ("missing", "present", "is_false"):
        return False, f"{name}=미기재 → 평가 불가(거짓 처리)"

    try:
        ok = fn(actual, expected)
    except ConditionError:
        return False, f"{name}={_fmt(actual)} → 형 불일치(거짓 처리)"

    if op in _NO_VALUE_OPS:
        detail = f"{name}={_fmt(actual)} {symbol}"
    elif op in ("contains", "not_contains"):
        detail = f"{name}(\"{_fmt(actual)}\") {symbol} \"{expected}\""
    else:
        detail = f"{name}={_fmt(actual)} {symbol} {_fmt(expected) if not isinstance(expected, list) else expected}"
    return ok, detail


def evaluate(node: Any, features: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    """조건 노드를 평가하고 (충족 여부, 근거 문구 목록) 을 돌려준다.

    Parameters
    ----------
    node:
        조건 노드 (논리 노드 또는 리프 노드).
    features:
        특징 이름 → 값 매핑 (:mod:`stick_defect_predictor.rules.features` 가 생성).

    Returns
    -------
    (bool, list of str)
        충족 여부와, **충족에 기여한 리프 조건들의 근거 문구**.
        거짓인 경우에는 실패 원인이 된 리프 문구를 돌려준다.

    Raises
    ------
    ConditionError
        조건 문법 오류 또는 존재하지 않는 특징 참조.
    """
    if not isinstance(node, Mapping):
        raise ConditionError(f"조건 노드는 매핑이어야 함: {node!r}")

    if "feature" in node:
        ok, detail = _eval_leaf(node, features)
        return ok, [detail]

    if "all" in node:
        traces: List[str] = []
        for child in node["all"]:
            ok, tr = evaluate(child, features)
            if not ok:
                return False, tr
            traces.extend(tr)
        return True, traces

    if "any" in node:
        failures: List[str] = []
        for child in node["any"]:
            ok, tr = evaluate(child, features)
            if ok:
                return True, tr
            failures.extend(tr)
        return False, failures

    if "none" in node:
        for child in node["none"]:
            ok, tr = evaluate(child, features)
            if ok:
                return False, [f"부정 조건 위반: {'; '.join(tr)}"]
        return True, ["부정 조건 전부 미충족"]

    if "not" in node:
        ok, tr = evaluate(node["not"], features)
        return (not ok), [f"NOT({'; '.join(tr)})"]

    raise ConditionError(f"인식할 수 없는 조건 노드: {sorted(node)}")


def collect_features(node: Any, out: set | None = None) -> set:
    """조건 트리가 참조하는 특징 이름을 모두 모은다 (규칙셋 검증용)."""
    out = set() if out is None else out
    if not isinstance(node, Mapping):
        return out
    if "feature" in node:
        out.add(node["feature"])
        return out
    for key in ("all", "any", "none"):
        for child in node.get(key, []) or []:
            collect_features(child, out)
    if "not" in node:
        collect_features(node["not"], out)
    return out
