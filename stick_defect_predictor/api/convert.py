"""pydantic 입력 ↔ 도메인 객체 변환.

API 계층과 물리·규칙 계층의 경계를 이 파일에 몰아 둔다. 덕분에 physics·rules 는
pydantic 을 임포트하지 않고, API 스키마가 바뀌어도 계산 코드가 흔들리지 않는다.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from ..data.schema import Material, Series, TrialRecord
from ..physics.inputs import (ChargeSpec, ContainerWall, CoolingSchedule, CoolingStep,
                              Geometry, MeltComposition, WaxCut)
from ..physics.void_model import VoidPrediction
from ..rules.engine import Diagnosis
from ..rules.features import CT_WARNING_PATTERNS, FEATURE_DOCS, THERMAL_CONDUCTIVITY_W_MK
from ..rules.similarity import SimilarCase
from .schemas import (AxialBinOut, ChargeIn, ContainerIn, CoolingStepIn, DefectRiskOut,
                      FormulationIn, GridPointOut, ProcessIn, RuleHitOut, ShrinkageOut,
                      SimilarCaseOut, SolidificationOut, WaxCutIn)

__all__ = ["charge_to_spec", "charge_to_features", "charge_from_record",
           "diagnosis_to_risks", "similar_to_out", "prediction_to_parts", "gridpoint_to_out"]


def _material(name: str) -> Material:
    """재질 문자열을 enum 으로. 알 수 없으면 PP."""
    try:
        return Material(name)
    except ValueError:
        return Material.PP


def charge_to_spec(charge: ChargeIn) -> ChargeSpec:
    """API 입력을 물리 계층 입력으로 변환한다."""
    f, p, c = charge.formulation, charge.process, charge.container
    comp = MeltComposition(
        wax_cuts=tuple(WaxCut(w.melting_point_C, w.mass_pct) for w in f.wax_cuts),
        oil_pct=f.oil_pct, powder_pct=f.powder_pct, water_pct=f.water_pct)
    wall = ContainerWall(
        conductivity_W_mK=THERMAL_CONDUCTIVITY_W_MK[_material(c.material)],
        thickness_m=c.wall_thickness_mm / 1000.0,
        external_h_W_m2K=c.external_h_W_m2K,
        fill_end_h_factor=c.fill_end_h_factor)
    cooling = CoolingSchedule(tuple(
        CoolingStep(s.env_temp_C, s.duration_s, s.label) for s in p.cooling))
    return ChargeSpec(composition=comp,
                      geometry=Geometry.from_mm(c.diameter_mm, c.depth_mm),
                      wall=wall, cooling=cooling, fill_temp_C=p.fill_temp_C,
                      label=charge.label, axial_superheat_K=p.axial_superheat_K)


def charge_to_features(charge: ChargeIn) -> Dict[str, Any]:
    """API 입력을 규칙 엔진의 특징 매핑으로 변환한다.

    :data:`FEATURE_DOCS` 의 키와 정확히 일치해야 규칙이 평가된다.
    임심부는 특징 공간에 없으므로 변환 대상에서도 빠진다.
    """
    f, p, c = charge.formulation, charge.process, charge.container
    spec = charge_to_spec(charge)
    comp = spec.composition
    mps = [w.melting_point_C for w in comp.wax_cuts]
    wax_total = comp.wax_pct
    le80 = sum(w.mass_pct for w in comp.wax_cuts if w.melting_point_C <= 80)
    mid = sum(w.mass_pct for w in comp.wax_cuts if 84 <= w.melting_point_C <= 86)
    high = sum(w.mass_pct for w in comp.wax_cuts if w.melting_point_C >= 88)
    ambient = sum(s.duration_s for s in p.cooling if s.env_temp_C > 10)
    chill = [s for s in p.cooling if s.env_temp_C <= 10]
    chill_s = sum(s.duration_s for s in chill)
    structure = c.structure_note
    mass = charge.fill_mass_g
    volume_cm3 = spec.geometry.volume_m3 * 1e6

    feats: Dict[str, Any] = {
        "series": f.series,
        "is_emulsion": f.series == Series.EMULSION.value,
        "wax_total_pct": wax_total,
        "wax_le80_pct": le80, "wax_84_86_pct": mid, "wax_88_92_pct": high,
        "wax_le80_share": le80 / wax_total if wax_total else None,
        "wax_high_share": high / wax_total if wax_total else None,
        "wax_mp_weighted": (sum(w.melting_point_C * w.mass_pct for w in comp.wax_cuts)
                            / wax_total) if wax_total else None,
        "wax_mp_max": max(mps) if mps else None,
        "wax_mp_min": min(mps) if mps else None,
        "wax_mp_span": (max(mps) - min(mps)) if mps else None,
        "oil_pct": f.oil_pct, "powder_pct": f.powder_pct, "water_pct": f.water_pct,
        "solids_pct": wax_total + f.powder_pct,
        "oil_wax_ratio": f.oil_pct / wax_total if wax_total else None,
        "powder_wax_ratio": f.powder_pct / wax_total if wax_total else None,
        "hardness": f.hardness,
        "fill_temp_C": p.fill_temp_C,
        "fill_temp_margin_C": (p.fill_temp_C - max(mps)) if mps else None,
        "slow_cool_s": ambient, "ambient_dwell_s": ambient,
        "chill_temp_C": chill[-1].env_temp_C if chill else None,
        "chill_s": chill_s, "total_thermal_s": ambient + chill_s,
        "room_temp_C": next((s.env_temp_C for s in p.cooling if s.env_temp_C > 10), None),
        "room_humidity_pct": None,
        "container_material": _material(c.material).value,
        "wall_k_W_mK": THERMAL_CONDUCTIVITY_W_MK[_material(c.material)],
        "depth_mm": c.depth_mm, "diameter_mm": c.diameter_mm,
        "aspect_ratio": c.depth_mm / c.diameter_mm if c.diameter_mm else None,
        "fill_volume_cm3": volume_cm3,
        "fill_mass_g": mass if mass is not None else volume_cm3 * 0.95,
        "structure_raw": structure,
        "back_fill": "백충전" in structure or not structure,
        "descending_fill": "하강 충전" in structure,
        "protective_cap": ("필캡" in structure) or ("보호캡" in structure),
        "direct_fill": "직접 충전" in structure,
        "tight_fit": c.tight_fit or ("밀착" in structure),
        "release_agent": c.release_agent,
        "ct_verdict": "", "cap_removal_kgf": None, "cap_spec_ok": None,
    }
    for name in CT_WARNING_PATTERNS:
        feats[name] = bool(charge.ct_warnings.get(name, False))

    missing = set(FEATURE_DOCS) - set(feats)
    if missing:  # pragma: no cover - 계약 위반 방지
        raise AssertionError(f"특징 누락: {sorted(missing)}")
    return feats


def charge_from_record(rec: TrialRecord) -> ChargeIn:
    """LT 레코드를 API 입력 형태로 되돌린다 (뷰어가 실측 사례를 불러올 때)."""
    f, p, c, g = rec.formulation, rec.process, rec.container, rec.geometry
    steps: List[CoolingStepIn] = [
        CoolingStepIn(env_temp_C=s.temp_C if s.temp_C is not None else 20.0,
                      duration_s=s.duration_s, label=s.raw)
        for s in p.effective_stages()]
    return ChargeIn(
        label=rec.key,
        formulation=FormulationIn(
            series=f.series.value,
            wax_cuts=[WaxCutIn(melting_point_C=w.melting_point_C, mass_pct=w.percent)
                      for w in f.wax.components],
            oil_pct=f.oil_pct, powder_pct=f.powder_pct, water_pct=f.water_pct,
            hardness=None if f.hardness_lt != f.hardness_lt else f.hardness_lt),
        process=ProcessIn(fill_temp_C=p.fill_temp_C or 85.0, cooling=steps),
        container=ContainerIn(
            depth_mm=c.depth_mm or 25.0, diameter_mm=g.diameter_mm or 29.0,
            material=c.body_material.value, wall_thickness_mm=1.2,
            structure_note=c.structure_raw, release_agent=c.release_agent,
            tight_fit=c.tight_fit),
        fill_mass_g=None if g.fill_mass_g != g.fill_mass_g else g.fill_mass_g,
        ct_warnings={},
    )


def _hit_out(h) -> RuleHitOut:
    """RuleHit → 응답 모델."""
    r = h.rule
    return RuleHitOut(
        rule_id=r.id, name=r.name, kind=r.kind.value,
        severity=r.severity.value if r.kind.value == "risk" else None,
        steps=r.steps if r.kind.value == "mitigation" else None,
        trace=list(h.trace), rationale=r.rationale, evidence_lt=list(r.evidence_lt),
        evidence_source=r.evidence_source, evidence_strength=r.evidence_strength.value,
        caveat=r.caveat, countermeasure=r.countermeasure)


def diagnosis_to_risks(dx: Diagnosis) -> List[DefectRiskOut]:
    """Diagnosis → 응답 모델 목록."""
    out = []
    for defect, risk in dx.risks.items():
        out.append(DefectRiskOut(
            defect=defect.value, level=risk.level.value, base_level=risk.base_level.value,
            reason=risk.reason(), applied_rules=risk.applied_rule_ids,
            evidence_lt=risk.evidence_lt, escalated=risk.escalated,
            hits=[_hit_out(h) for h in risk.hits],
            mitigations=[_hit_out(h) for h in risk.mitigations],
            notes=[_hit_out(h) for h in risk.notes]))
    return out


def similar_to_out(cases: List[SimilarCase]) -> List[SimilarCaseOut]:
    """SimilarCase → 응답 모델."""
    return [SimilarCaseOut(lt_no=c.lt_no, product_name=c.product_name,
                           distance=round(c.distance, 4), pinhole=c.pinhole,
                           defects=c.defects, top_axes=[n for n, _ in c.contributions])
            for c in cases]


def prediction_to_parts(p: VoidPrediction) -> Dict[str, Any]:
    """VoidPrediction → 응답 구성 요소들."""
    r = p.radial
    front = [None if (v != v) else round(v * 1000, 4) for v in r.front_radius_m]
    bins: List[AxialBinOut] = []
    if p.axial is not None and p.axial_void_m3.size:
        slice_v = p.axial.slice_volume_m3
        for i, v in enumerate(p.axial_void_m3):
            bins.append(AxialBinOut(
                z_from=float(p.z_edges_fraction[i]), z_to=float(p.z_edges_fraction[i + 1]),
                void_mm3=float(v * 1e9),
                void_fraction_of_slice=float(v / slice_v) if slice_v else 0.0))
    return {
        "shrinkage": ShrinkageOut(
            beta_eff=p.shrinkage.beta_eff,
            beta_crystallization=p.shrinkage.beta_crystallization,
            beta_oil_thermal=p.shrinkage.beta_oil_thermal,
            volume_fractions={k: round(v, 5) for k, v in p.shrinkage.volume_fractions.items()},
            formula=p.shrinkage.explain()),
        "solidification": SolidificationOut(
            t_surface_s=r.t_surface_s, t_center_s=r.t_center_s, delta_t_s=r.delta_t_s,
            feed_cutoff_s=p.feed_cutoff_s,
            initial_solid_fraction=r.initial_solid_fraction,
            density_kg_m3=r.density_kg_m3,
            front_times_s=[float(t) for t in r.times_s],
            front_radius_mm=front, notes=list(r.notes)),
        "axial_bins": bins,
        "depth_sensitivity": {f"{int(q*100)}%": p.depth_at(q)
                              for q in (0.5, 0.75, 0.9, 0.95, 0.99)
                              if p.depth_at(q) is not None},
    }


def gridpoint_to_out(g) -> GridPointOut:
    """GridPoint → 응답 모델."""
    return GridPointOut(
        depth_mm=round(g.depth_mm, 2), diameter_mm=round(g.diameter_mm, 2),
        wall_thickness_mm=g.wall_thickness_mm, material=g.material.value,
        aspect_ratio=round(g.aspect_ratio, 3),
        fill_volume_cm3=round(g.fill_volume_cm3, 2),
        void_ratio=g.void_ratio, void_volume_mm3=round(g.void_volume_mm3, 2),
        depth_fraction=g.depth_fraction, zone=g.zone.value, safe=g.safe, label=g.label())
