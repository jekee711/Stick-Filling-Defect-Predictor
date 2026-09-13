/**
 * Three.js 씬 — 스틱 본체(반투명) + 내부 공극 + 용기 단면 + 고화 전선 애니메이션.
 *
 * 좌표 약속
 *   y 축이 스틱 축방향이다. **y = +h/2 가 얼굴면(완제품 상부), y = -h/2 가 충전구(하부)**.
 *   API 의 z/H 는 0 이 얼굴면이므로  y = h/2 - (z/H)·h  로 대응시킨다.
 *
 * 오프라인 원칙: Three.js 는 ../vendor 에 동봉한 것을 import map 으로 불러온다.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/** 색 팔레트. 색만으로 구분되지 않도록 라벨을 항상 함께 붙인다(접근성). */
export const COLORS = {
  shell: 0x8aa3c0,     // 스틱 본체 (반투명)
  container: 0x5b6673, // 용기 벽
  void: 0xf85149,      // 공극
  melt: 0xff8c42,      // 용탕
  solid: 0x4b7bec,     // 고체
  observed: 0xffc857,  // LT 관측 구간
};

export class StickViewer {
  /**
   * @param {HTMLElement} host 캔버스를 담을 요소
   */
  constructor(host) {
    this.host = host;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0e1116);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 2000);
    this.camera.position.set(70, 42, 74);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    host.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this.scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x20262e, 1.5));
    const key = new THREE.DirectionalLight(0xffffff, 1.5);
    key.position.set(1, 2, 1.4);
    this.scene.add(key);

    /** 씬 그래프 루트 — 재생성 시 통째로 비운다. */
    this.root = new THREE.Group();
    this.scene.add(this.root);

    this.state = {
      geometry: null, bins: [], front: null,
      section: false, showVoid: true, showObserved: false,
      observedFraction: null, progress: 1,
    };

    this._onResize = this._resize.bind(this);
    addEventListener('resize', this._onResize);
    this._resize();
    this._tick();
  }

  _resize() {
    const w = this.host.clientWidth || 640;
    const h = this.host.clientHeight || 480;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _tick() {
    requestAnimationFrame(() => this._tick());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  /** 씬 그래프를 비우고 GPU 자원을 해제한다. */
  _clear() {
    this.root.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) (Array.isArray(o.material) ? o.material : [o.material])
        .forEach((m) => m.dispose());
    });
    this.root.clear();
  }

  /**
   * 예측 결과로 씬을 다시 만든다.
   * @param {{geometry_mm:{radius_mm:number,height_mm:number}, axial_bins:Array,
   *          solidification:{front_times_s:number[],front_radius_mm:(number|null)[]}}} pred
   * @param {{wallThicknessMm:number, observedFraction:?number}} opts
   */
  build(pred, opts = {}) {
    this._clear();
    const R = pred.geometry_mm.radius_mm;
    const H = pred.geometry_mm.height_mm;
    const wall = opts.wallThicknessMm ?? 1.2;
    this.state.geometry = { R, H, wall };
    this.state.bins = pred.axial_bins || [];
    this.state.front = pred.solidification || null;
    this.state.observedFraction = opts.observedFraction ?? null;

    // 카메라를 형상 크기에 맞춰 정렬한다 (대각선을 화각 안에 넣는다).
    const diag = Math.hypot(H, R * 2 + wall * 2);
    const dist = (diag / 2) / Math.tan((this.camera.fov * Math.PI / 180) / 2) * 1.45;
    this.camera.position.set(dist * 0.62, dist * 0.42, dist * 0.66);
    this.camera.near = dist / 100;
    this.camera.far = dist * 12;
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    this.controls.update();

    this._buildContainer(R, H, wall);
    this._buildStick(R, H);
    this._buildVoids(R, H);
    this._buildObserved(R, H);
    this._buildAxis(R, H);
    this.applyView();
  }

  /** 용기 벽 — 단면 보기에서 절반만 남긴다. */
  _buildContainer(R, H, wall) {
    const g = new THREE.CylinderGeometry(R + wall, R + wall, H + wall * 2, 64, 1, false,
      0, Math.PI * 2);
    const m = new THREE.MeshStandardMaterial({
      color: COLORS.container, transparent: true, opacity: 0.16,
      side: THREE.DoubleSide, roughness: 0.9, depthWrite: false,
    });
    this.container = new THREE.Mesh(g, m);
    this.root.add(this.container);

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(
        new THREE.CylinderGeometry(R + wall, R + wall, H + wall * 2, 64), 30),
      new THREE.LineBasicMaterial({ color: COLORS.container, transparent: true, opacity: 0.5 }));
    this.containerEdges = edges;
    this.root.add(edges);
  }

  /** 스틱 본체 — 고화 전선 애니메이션을 위해 용탕 코어와 고체 껍질 둘로 만든다. */
  _buildStick(R, H) {
    const shell = new THREE.Mesh(
      new THREE.CylinderGeometry(R, R, H, 64, 1),
      new THREE.MeshStandardMaterial({
        color: COLORS.shell, transparent: true, opacity: 0.34,
        roughness: 0.4, metalness: 0.08, depthWrite: false, side: THREE.DoubleSide,
      }));
    this.shell = shell;
    this.root.add(shell);

    // 반투명만으로는 형상이 읽히지 않으므로 윤곽선을 함께 그린다.
    // 임계각 30° 를 주어 옆면 세로선을 걸러 내고 위·아래 테두리만 남긴다.
    this.shellEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.CylinderGeometry(R, R, H, 64), 30),
      new THREE.LineBasicMaterial({ color: COLORS.shell, transparent: true, opacity: 0.9 }));
    this.root.add(this.shellEdges);

    const solid = new THREE.Mesh(
      new THREE.CylinderGeometry(R, R, H, 64, 1),
      new THREE.MeshStandardMaterial({
        color: COLORS.solid, transparent: true, opacity: 0.34, roughness: 0.6,
        depthWrite: false, side: THREE.DoubleSide,
      }));
    this.solidShell = solid;
    this.root.add(solid);

    const melt = new THREE.Mesh(
      new THREE.CylinderGeometry(R, R, H * 0.999, 48, 1),
      new THREE.MeshStandardMaterial({
        color: COLORS.melt, transparent: true, opacity: 0.55, roughness: 0.35,
        emissive: COLORS.melt, emissiveIntensity: 0.25,
      }));
    this.meltCore = melt;
    this.root.add(melt);
  }

  /**
   * 공극 — 슬라이스별 부피를 **실제 위치·크기**로 표시한다.
   * 슬라이스 공극을 그 높이에 놓인 원반(디스크)으로 환산하되, 반경은 실제 공극 부피에서
   * 역산한다. 데모의 핵심이 "어디에 얼마나 생기는지 눈으로 보이는 것"이므로
   * 과장하지 않고 부피를 보존한다.
   */
  _buildVoids(R, H) {
    this.voidGroup = new THREE.Group();
    const bins = this.state.bins;
    if (!bins.length) { this.root.add(this.voidGroup); return; }

    // 슬라이스별 공극 부피에서 등가 반경을 구한다: V = π r² t → r = √(V/(π t)).
    // 부피를 보존하므로 "얼마나 생겼는지"가 과장되지 않는다.
    const pts = [];
    let any = false;
    for (const b of bins) {
      const t = (b.z_to - b.z_from) * H;
      const r = Math.min(R * 0.95, Math.sqrt(Math.max(b.void_mm3, 0) / (Math.PI * t)));
      const y = H / 2 - ((b.z_from + b.z_to) / 2) * H;
      pts.push({ r, y });
      if (r > 1e-3) any = true;
    }
    if (!any) { this.root.add(this.voidGroup); return; }

    // 위(얼굴면) 쪽 끝을 0 으로 닫아 수축관(shrinkage pipe) 형태로 잇는다.
    const profile = [];
    const top = pts[0];
    profile.push(new THREE.Vector2(0.0001, top.y + (H / bins.length) / 2));
    for (const p of pts) profile.push(new THREE.Vector2(Math.max(p.r, 0.0001), p.y));
    const bottom = pts[pts.length - 1];
    profile.push(new THREE.Vector2(Math.max(bottom.r, 0.0001), -H / 2));
    profile.push(new THREE.Vector2(0.0001, -H / 2));

    const mesh = new THREE.Mesh(
      new THREE.LatheGeometry(profile, 48),
      new THREE.MeshStandardMaterial({
        color: COLORS.void, roughness: 0.28, metalness: 0.15,
        emissive: COLORS.void, emissiveIntensity: 0.4, side: THREE.DoubleSide,
      }));
    mesh.userData.bins = bins;
    this.voidGroup.add(mesh);
    this.root.add(this.voidGroup);
  }

  /** LT 원문 관측 구간(예: 하부 1/3)을 반투명 띠로 겹쳐 보여 준다. */
  _buildObserved(R, H) {
    this.observedGroup = new THREE.Group();
    const frac = this.state.observedFraction;
    if (frac && frac > 0) {
      const t = frac * H;
      const band = new THREE.Mesh(
        new THREE.CylinderGeometry(R * 1.06, R * 1.06, t, 48, 1, true),
        new THREE.MeshBasicMaterial({
          color: COLORS.observed, transparent: true, opacity: 0.28,
          side: THREE.DoubleSide, depthWrite: false,
        }));
      band.position.y = -H / 2 + t / 2;               // 충전구(하부) 쪽에서 위로
      this.observedGroup.add(band);
    }
    this.root.add(this.observedGroup);
  }

  /** 얼굴면·충전구를 알려 주는 축 표시 (색만으로 구분되지 않게 하는 보조 수단). */
  _buildAxis(R, H) {
    const g = new THREE.Group();
    const mk = (y, color) => {
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(R * 1.12, 0.35, 8, 48),
        new THREE.MeshBasicMaterial({ color }));
      ring.rotation.x = Math.PI / 2;
      ring.position.y = y;
      g.add(ring);
    };
    mk(H / 2, 0x8b949e);      // 얼굴면
    mk(-H / 2, 0xf0883e);     // 충전구
    this.root.add(g);
  }

  /** 토글·시간 상태를 씬에 반영한다. */
  applyView() {
    const { section, showVoid, showObserved, progress } = this.state;
    const geo = this.state.geometry;
    if (!geo) return;

    // 단면 보기 — 길이 방향으로 잘라 실물 절단면 사진과 나란히 비교한다.
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
    const planes = section ? [plane] : [];
    this.renderer.localClippingEnabled = section;
    [this.shell, this.solidShell, this.meltCore, this.container, this.shellEdges]
      .forEach((m) => {
        if (m) { m.material.clippingPlanes = planes; m.material.needsUpdate = true; }
      });
    this.voidGroup.children.forEach((m) => {
      m.material.clippingPlanes = planes; m.material.needsUpdate = true;
    });
    if (this.containerEdges) this.containerEdges.visible = !section;

    this.voidGroup.visible = showVoid;
    this.observedGroup.visible = showObserved;

    // 고화 전선 — progress 1 이면 전부 고체, 0 이면 전부 용탕.
    const front = this._frontRadiusAt(progress);
    const R = geo.R;
    if (front === null) {                       // 아직 껍질이 형성되지 않음
      this.meltCore.visible = true;
      this.meltCore.scale.set(1, 1, 1);
      this.solidShell.visible = false;
      this.shell.visible = false;
    } else if (front <= 1e-6) {                 // 완전 고화
      this.meltCore.visible = false;
      this.solidShell.visible = false;
      this.shell.visible = true;
    } else {
      const s = Math.max(front / R, 0.02);
      this.meltCore.visible = true;
      this.meltCore.scale.set(s, 1, s);
      this.solidShell.visible = true;
      this.shell.visible = false;
    }
    if (this.shellEdges) this.shellEdges.visible = !section;
    // 애니메이션 중에는 공극을 숨긴다 — 공극은 고화가 끝난 뒤의 결과물이다.
    this.voidGroup.visible = showVoid && progress >= 0.999;
  }

  /**
   * 진행도(0~1)에 대응하는 고화 전선 반경(mm)을 돌려준다.
   * @returns {?number} null 이면 전선 미형성(전부 용탕), 0 이면 완전 고화.
   */
  _frontRadiusAt(progress) {
    const f = this.state.front;
    if (!f || !f.front_times_s?.length) return 0;
    const n = f.front_times_s.length;
    const i = Math.min(n - 1, Math.max(0, Math.round(progress * (n - 1))));
    const v = f.front_radius_mm[i];
    return v === null || v === undefined ? null : v;
  }

  /** 진행도에 해당하는 시각(초). */
  timeAt(progress) {
    const f = this.state.front;
    if (!f || !f.front_times_s?.length) return 0;
    const n = f.front_times_s.length;
    const i = Math.min(n - 1, Math.max(0, Math.round(progress * (n - 1))));
    return f.front_times_s[i];
  }

  set section(v) { this.state.section = v; this.applyView(); }
  set showVoid(v) { this.state.showVoid = v; this.applyView(); }
  set showObserved(v) { this.state.showObserved = v; this.applyView(); }
  set progress(v) { this.state.progress = v; this.applyView(); }

  dispose() {
    removeEventListener('resize', this._onResize);
    this._clear();
    this.renderer.dispose();
  }
}
