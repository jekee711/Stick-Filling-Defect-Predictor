/**
 * 폼 ↔ API ↔ 3D 뷰어 연결.
 *
 * 완전 오프라인: 같은 오리진의 FastAPI 만 호출한다. 외부 요청·CDN·원격 폰트 없음.
 * 빌드 단계 없음: 이 파일과 viewer.js 두 개의 ES 모듈이 전부다.
 */
import { StickViewer, COLORS } from './viewer.js';

const $ = (id) => document.getElementById(id);
const statusEl = $('status');

/** 슬라이더 id → 표시 단위 */
const UNITS = {
  depth: 'mm', diameter: 'mm', wall: 'mm', fill: '℃', slow: 's',
  chill: '℃', chills: 's', wax84: '%', wax88: '%', wax80: '%',
  oil: '%', powder: '%', water: '%',
};

const viewer = new StickViewer($('canvas-wrap'));
let observedFraction = null;   // 현재 불러온 LT 사례의 관측 구간
let lastPredict = null;
let inFlight = null;

function setStatus(text, kind = '') {
  statusEl.textContent = text;
  statusEl.className = 'status' + (kind ? ' ' + kind : '');
}

/** 현재 폼 값을 API 의 ChargeIn 으로 만든다. */
function buildCharge() {
  const num = (id) => parseFloat($(id).value);
  const waxCuts = [];
  if (num('wax84') > 0) waxCuts.push({ melting_point_C: 84, mass_pct: num('wax84') });
  if (num('wax88') > 0) waxCuts.push({ melting_point_C: 88, mass_pct: num('wax88') });
  if (num('wax80') > 0) waxCuts.push({ melting_point_C: 78, mass_pct: num('wax80') });
  if (!waxCuts.length) waxCuts.push({ melting_point_C: 84, mass_pct: 1 });

  const cooling = [];
  if (num('slow') > 0) {
    cooling.push({ env_temp_C: 21, duration_s: num('slow'), label: '상온 서냉' });
  }
  cooling.push({ env_temp_C: num('chill'), duration_s: num('chills'), label: '냉각' });

  return {
    label: $('trial').value || '사용자 입력',
    formulation: {
      series: num('water') > 5 ? '유화' : '유분산',
      wax_cuts: waxCuts,
      oil_pct: num('oil'), powder_pct: num('powder'), water_pct: num('water'),
      hardness: null,
    },
    process: { fill_temp_C: num('fill'), cooling, axial_superheat_K: 5.0 },
    container: {
      depth_mm: num('depth'), diameter_mm: num('diameter'),
      material: $('material').value, wall_thickness_mm: num('wall'),
      external_h_W_m2K: 25.0, fill_end_h_factor: 0.25,
      structure_note: '백충전', release_agent: false, tight_fit: false,
    },
    fill_mass_g: null,
    ct_warnings: {},
  };
}

async function post(path, body) {
  const res = await fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} → ${res.status} ${await res.text()}`);
  return res.json();
}

/** 예측 + 진단을 동시에 요청하고 화면을 갱신한다. */
async function recalc() {
  if (inFlight) return;                       // 계산 중 중복 요청 방지
  const charge = buildCharge();
  setStatus('계산 중…', 'busy');
  inFlight = Promise.all([
    post('/api/predict', charge),
    post('/api/diagnose', charge),
  ]);
  try {
    const [pred, diag] = await inFlight;
    lastPredict = pred;
    viewer.build(pred, {
      wallThicknessMm: charge.container.wall_thickness_mm,
      observedFraction,
    });
    viewer.progress = parseFloat($('time').value) / 100;
    renderVerdict(pred);
    renderRisks(diag);
    $('evidence').textContent = pred.evidence_text;
    setStatus(`완료 · 실행 #${pred.run_id ?? '-'}`);
  } catch (err) {
    setStatus(String(err.message || err), 'error');
  } finally {
    inFlight = null;
  }
}

function pct(x, d = 3) { return (x * 100).toFixed(d) + ' %'; }

function renderVerdict(p) {
  const s = p.solidification;
  const depth = p.depth_fraction
    ? `${p.depth_mm.toFixed(1)} mm (높이의 ${p.depth_fraction.toFixed(2)})` : '—';
  $('verdict').innerHTML = `
    <h2>Layer 2 — 물리 기반 공극 예측</h2>
    <div class="kv">
      <span>공극 부피 V_void</span><b>${p.void_volume_mm3.toFixed(1)} mm³</b>
      <span>공극 부피비 V_void/V_fill</span><b>${pct(p.void_ratio)}</b>
      <span>발생 구간</span><b>${p.zone}</b>
      <span>침투 깊이 (충전구 기준)</span><b>${depth}</b>
      <span>유효 수축률 β_eff</span><b>${pct(p.shrinkage.beta_eff, 2)}</b>
      <span>보충 차단 시각 t_cut</span><b>${s.feed_cutoff_s?.toFixed(0) ?? '—'} s</b>
      <span>표면/중심 고화 t_s / t_c</span><b>${s.t_surface_s?.toFixed(0) ?? '—'} / ${s.t_center_s?.toFixed(0) ?? '—'} s</b>
      <span>충전 시점 고상분율</span><b>${s.initial_solid_fraction.toFixed(3)}</b>
    </div>
    <p class="note">참고 판정 <span class="tag ${p.pinhole_predicted ? 'High' : 'Low'}">${
      p.pinhole_predicted ? '핀홀 발생 예측' : '핀홀 미발생 예측'}</span>
      — LOO 검증에서 발생 여부 판별력은 우연 수준(AUC 0.36)이므로 단독 근거로 쓰지 마세요.
      이 모델이 재현하는 것은 <b>공극의 위치와 규모</b>입니다.</p>`;
}

function renderRisks(diag) {
  const box = $('risks');
  box.innerHTML = '<h2 style="font-size:13px;margin:0 0 6px">Layer 1 — 규칙 기반 위험도</h2>';
  for (const r of diag.risks) {
    const el = document.createElement('div');
    el.className = 'risk';
    const rules = [...r.hits, ...r.mitigations, ...r.notes].map((h) => `
      <div class="rule">
        <code>${h.rule_id}</code> ${h.name}
        <div class="trace">조건: ${h.trace.join(' AND ')}</div>
        <div>근거 LT: ${h.evidence_lt.join(', ')} · 근거 강도 ${h.evidence_strength}</div>
        ${h.caveat ? `<div class="caveat">한계: ${h.caveat}</div>` : ''}
        ${h.countermeasure ? `<div>권고: ${h.countermeasure}</div>` : ''}
      </div>`).join('');
    el.innerHTML = `<header><h3>${r.defect}</h3>
        <span class="tag ${r.level}">${r.level}</span></header>
      <div class="note">${r.reason}</div>${rules}`;
    box.appendChild(el);
  }
}

/** Layer 3 — 용기 형상 역설계. */
async function runInverse() {
  setStatus('역설계 격자 탐색 중… (수 십 초)', 'busy');
  try {
    const body = {
      charge: buildCharge(),
      depth_mm: [20, 24, 28, 32, 36, 40],
      wall_thickness_mm: [0.8, 1.2, 1.6],
      materials: ['PP', 'ABS', 'POM'],
      preserve_fill_volume: true,
      threshold: 0.006,
    };
    const res = await post('/api/inverse', body);
    const rows = res.points
      .slice().sort((a, b) => a.void_ratio - b.void_ratio).slice(0, 12)
      .map((p) => `<tr>
        <td><span class="tag ${p.label}">${p.label}</span></td>
        <td>${p.depth_mm}</td><td>${p.diameter_mm}</td>
        <td>${p.wall_thickness_mm}</td><td>${p.material}</td>
        <td>${(p.void_ratio * 100).toFixed(3)}</td></tr>`).join('');
    $('inverse-out').innerHTML = `
      <div class="risk"><h3>Layer 3 — 용기 형상 역설계</h3>
      <div class="note">${res.summary}</div>
      <div class="note">기준 사양: ${(res.baseline.void_ratio * 100).toFixed(3)} %
        (${res.baseline.depth_mm} × Ø${res.baseline.diameter_mm} mm,
        ${res.baseline.material}) — <span class="tag ${res.baseline.label}">${res.baseline.label}</span></div>
      <table class="grid"><thead><tr>
        <th>판정</th><th>깊이mm</th><th>내경mm</th><th>벽mm</th><th>재질</th><th>공극비%</th>
      </tr></thead><tbody>${rows}</tbody></table>
      <p class="note">${res.note}</p></div>`;
    setStatus(`역설계 완료 · 안전 ${res.safe_count}/${res.points.length}`);
  } catch (err) {
    setStatus(String(err.message || err), 'error');
  }
}

/** LT 실측 사례를 폼에 채운다. */
async function loadTrial(lt) {
  observedFraction = null;
  if (!lt) { $('show-obs').checked = false; return recalc(); }
  setStatus('LT 사례 불러오는 중…', 'busy');
  const t = await (await fetch(`/api/trials/${encodeURIComponent(lt)}`)).json();
  const c = t.charge;
  $('depth').value = c.container.depth_mm;
  $('diameter').value = c.container.diameter_mm;
  $('material').value = c.container.material;
  $('fill').value = c.process.fill_temp_C;
  const warm = c.process.cooling.filter((s) => s.env_temp_C > 10);
  const cold = c.process.cooling.filter((s) => s.env_temp_C <= 10);
  $('slow').value = warm.reduce((a, s) => a + s.duration_s, 0);
  $('chill').value = cold.length ? cold[cold.length - 1].env_temp_C : -5;
  $('chills').value = cold.reduce((a, s) => a + s.duration_s, 0) || 300;
  const cut = (lo, hi) => c.formulation.wax_cuts
    .filter((w) => w.melting_point_C >= lo && w.melting_point_C <= hi)
    .reduce((a, w) => a + w.mass_pct, 0);
  $('wax84').value = cut(84, 86);
  $('wax88').value = cut(88, 92);
  $('wax80').value = cut(0, 80);
  $('oil').value = c.formulation.oil_pct;
  $('powder').value = c.formulation.powder_pct;
  $('water').value = c.formulation.water_pct;
  syncOutputs();

  observedFraction = t.pinhole_depth_fraction;
  $('show-obs').disabled = !observedFraction;
  $('show-obs').checked = !!observedFraction;
  await recalc();
  viewer.showObserved = !!observedFraction;
  if (t.pinhole) {
    setStatus(`${t.lt_no} — LT 실측: 핀홀 ${t.pinhole_zone}` +
      (observedFraction ? ` ${observedFraction.toFixed(2)}·H` : ''));
  } else {
    setStatus(`${t.lt_no} — LT 실측: 핀홀 미발생`);
  }
}

/** 슬라이더 값 표시를 갱신한다. */
function syncOutputs() {
  for (const id of Object.keys(UNITS)) {
    const out = $(`${id}-out`);
    if (out) out.textContent = `${$(id).value} ${UNITS[id]}`;
  }
}

function renderLegend() {
  const hex = (n) => '#' + n.toString(16).padStart(6, '0');
  $('legend').innerHTML = [
    ['스틱 본체 (반투명)', COLORS.shell],
    ['용탕 (미고화)', COLORS.melt],
    ['고체 (고화 완료)', COLORS.solid],
    ['예측 공극 = 핀홀', COLORS.void],
    ['LT 관측 구간', COLORS.observed],
  ].map(([label, c]) =>
    `<div class="row"><span class="swatch" style="background:${hex(c)}"></span>${label}</div>`
  ).join('') + '<div class="row" style="color:#8b949e">회색 링 = 얼굴면 / 주황 링 = 충전구</div>';
}

// ── 이벤트 연결 ──────────────────────────────────────────────
let debounce = null;
function onInput() {
  syncOutputs();
  if (!$('auto').checked) return;
  clearTimeout(debounce);
  debounce = setTimeout(recalc, 350);   // 슬라이더 드래그 중 요청 폭주를 막는다
}
for (const id of Object.keys(UNITS)) $(id).addEventListener('input', onInput);
$('material').addEventListener('change', onInput);
$('recalc').addEventListener('click', recalc);
$('inverse').addEventListener('click', runInverse);
$('trial').addEventListener('change', (e) => loadTrial(e.target.value));

$('btn-section').addEventListener('click', (e) => {
  const on = e.target.getAttribute('aria-pressed') !== 'true';
  e.target.setAttribute('aria-pressed', String(on));
  e.target.textContent = on ? '단면 보기 해제' : '단면 보기';
  viewer.section = on;
});
$('show-void').addEventListener('change', (e) => { viewer.showVoid = e.target.checked; });
$('show-obs').addEventListener('change', (e) => { viewer.showObserved = e.target.checked; });

$('time').addEventListener('input', (e) => {
  const p = parseFloat(e.target.value) / 100;
  viewer.progress = p;
  $('time-out').textContent = p >= 0.999
    ? '고화 완료' : `t = ${viewer.timeAt(p).toFixed(0)} s`;
});

let playing = null;
$('btn-play').addEventListener('click', (e) => {
  if (playing) {
    clearInterval(playing); playing = null;
    e.target.setAttribute('aria-pressed', 'false');
    e.target.textContent = '고화 애니메이션';
    return;
  }
  e.target.setAttribute('aria-pressed', 'true');
  e.target.textContent = '정지';
  let v = 0;
  playing = setInterval(() => {
    v += 1.2;
    if (v > 100) v = 0;
    $('time').value = String(v);
    $('time').dispatchEvent(new Event('input'));
  }, 40);
});

// ── 초기화 ──────────────────────────────────────────────────
(async function init() {
  renderLegend();
  syncOutputs();
  try {
    const trials = await (await fetch('/api/trials')).json();
    const sel = $('trial');
    for (const t of trials) {
      const o = document.createElement('option');
      o.value = t.key;
      o.textContent = `${t.lt_no} — ${t.product_name}${t.pinhole ? ' (핀홀)' : ''}`;
      sel.appendChild(o);
    }
  } catch {
    setStatus('데이터셋 없음 — 직접 입력만 가능합니다');
  }
  await recalc();
})();
