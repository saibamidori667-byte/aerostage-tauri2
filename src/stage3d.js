import * as THREE from 'three';
import { MIDI_MIN, MIDI_MAX, BLACK_NOTE_SET, lowerBoundByMaxEnd } from './instruments.js';

function lowerBoundNoteTime(arr, target) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid].time < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export class Stage3D {
  constructor(container, onManualKeyPress) {
    this.container = container;
    this.onManualKeyPress = onManualKeyPress;
    this.contextLost = false;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070912);
    this.scene.fog = new THREE.FogExp2(0x070912, 0.0155);

    this.camera = new THREE.PerspectiveCamera(45, window.innerWidth / Math.max(1, window.innerHeight), 0.1, 180);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.18;
    container.appendChild(this.renderer.domElement);

    // WebGL context loss protection (prevents black-screen crash on Android background/memory pressure)
    this.renderer.domElement.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
    }, false);
    this.renderer.domElement.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
      this.resize();
    }, false);

    this.dummyObj = new THREE.Object3D();
    this.initColor = new THREE.Color(0x38bdf8);
    this.tempColor = new THREE.Color();

    this.keyMap = new Map();
    this.whiteKeyMeshes = [];
    this.blackKeyMeshes = [];
    this.manualKeyTimers = new Map();

    this._setupLightsAndFloor();
    this._createGlowTexture();
    this._buildPiano();
    this._buildPianoBars();
    this.guitarRig = this._buildFretboard(
      6, 1.65, 7.6, 0x1e1326,
      [0xf43f5e, 0xe879f9, 0xc084fc, 0x818cf8, 0x38bdf8, 0x2dd4bf],
      [-8.3, 0.35, -1.5], [0.24, 0.42, 0]
    );
    this.bassRig = this._buildFretboard(
      4, 1.35, 7.4, 0x211912,
      [0xf59e0b, 0xfbbf24, 0xfcd34d, 0xfde68a],
      [-6.1, 0.45, -5.6], [0.22, 0.28, 0]
    );
    this._buildVocalsRig();
    this._buildStringsRig();
    this._buildBrassRig();
    this._buildWoodwindRig();
    this._buildSynthRig();
    this._buildDrumKit();
    this._buildParticles();
    this._setupCameraAndInput();
  }

  _setupLightsAndFloor() {
    this.scene.add(new THREE.AmbientLight(0x7c8ea8, 1.35));
    const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.85);
    keyLight.position.set(6, 20, 14);
    this.scene.add(keyLight);

    // Use decay = 1 for predictable vibrant neon stage lighting in modern Three.js
    this.rimCyan = new THREE.PointLight(0x22d3ee, 5.5, 36, 1.0);
    this.rimCyan.position.set(0, 6.2, -3.5);
    this.scene.add(this.rimCyan);

    this.rimMagenta = new THREE.PointLight(0xe879f9, 4.4, 28, 1.0);
    this.rimMagenta.position.set(-9.2, 5.0, 0.5);
    this.scene.add(this.rimMagenta);

    this.rimAmber = new THREE.PointLight(0xf59e0b, 4.2, 28, 1.0);
    this.rimAmber.position.set(6.5, 5.0, -5.8);
    this.scene.add(this.rimAmber);

    this.rimEmerald = new THREE.PointLight(0x34d399, 4.0, 26, 1.0);
    this.rimEmerald.position.set(9.5, 4.5, 0.0);
    this.scene.add(this.rimEmerald);

    this.rimViolet = new THREE.PointLight(0xa78bfa, 3.6, 24, 1.0);
    this.rimViolet.position.set(0, 4.2, -5.0);
    this.scene.add(this.rimViolet);

    const gridHelper = new THREE.GridHelper(64, 46, 0x1e293b, 0x0f172a);
    gridHelper.position.y = -0.55;
    this.scene.add(gridHelper);

    const floorMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(82, 82),
      new THREE.MeshStandardMaterial({ color: 0x090d1a, roughness: 0.55, metalness: 0.35 })
    );
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.position.y = -0.57;
    this.scene.add(floorMesh);
  }

  _createGlowTexture() {
    const glowCanvas = document.createElement('canvas');
    glowCanvas.width = 64;
    glowCanvas.height = 64;
    const gctx = glowCanvas.getContext('2d');
    const rad = gctx.createRadialGradient(32, 32, 2, 32, 32, 30);
    rad.addColorStop(0, 'rgba(255,255,255,1)');
    rad.addColorStop(0.35, 'rgba(56,189,248,0.85)');
    rad.addColorStop(1, 'rgba(56,189,248,0)');
    gctx.fillStyle = rad;
    gctx.fillRect(0, 0, 64, 64);
    this.glowTex = new THREE.CanvasTexture(glowCanvas);
  }

  _buildPiano() {
    const pianoGroup = new THREE.Group();
    this.scene.add(pianoGroup);
    this.whiteKeyW = 0.34;
    this.blackKeyW = 0.20;
    const whiteKeyGap = 0.028;
    const whiteKeyStep = this.whiteKeyW + whiteKeyGap;
    const whiteKeyLen = 1.95;
    const whiteKeyH = 0.23;
    const blackKeyLen = 1.22;
    const blackKeyH = 0.21;

    let whiteCount = 0;
    for (let m = MIDI_MIN; m <= MIDI_MAX; m++) {
      if (!BLACK_NOTE_SET.has(m % 12)) whiteCount++;
    }
    const pianoTotalWidth = whiteCount * whiteKeyStep;
    const pianoStartX = -pianoTotalWidth / 2 + whiteKeyStep / 2;

    const chassisMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.35, metalness: 0.6 });
    const chassisBack = new THREE.Mesh(new THREE.BoxGeometry(pianoTotalWidth + 0.7, 0.7, 0.72), chassisMat);
    chassisBack.position.set(0, 0.08, -1.38);
    pianoGroup.add(chassisBack);

    const chassisBase = new THREE.Mesh(new THREE.BoxGeometry(pianoTotalWidth + 0.7, 0.28, 2.45), chassisMat);
    chassisBase.position.set(0, -0.28, -0.1);
    pianoGroup.add(chassisBase);

    const accentStrip = new THREE.Mesh(
      new THREE.BoxGeometry(pianoTotalWidth + 0.3, 0.035, 0.04),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    accentStrip.position.set(0, 0.22, -1.01);
    pianoGroup.add(accentStrip);

    const whiteGeo = new THREE.BoxGeometry(this.whiteKeyW, whiteKeyH, whiteKeyLen);
    whiteGeo.translate(0, -whiteKeyH / 2, whiteKeyLen / 2);
    const blackGeo = new THREE.BoxGeometry(this.blackKeyW, blackKeyH, blackKeyLen);
    blackGeo.translate(0, -blackKeyH / 2, blackKeyLen / 2);
    const glowRingGeo = new THREE.PlaneGeometry(0.4, 0.4);

    let wIdx = 0;
    for (let m = MIDI_MIN; m <= MIDI_MAX; m++) {
      const isBlack = BLACK_NOTE_SET.has(m % 12);
      const colHex = this._getPianoBarColor(m);
      const pivot = new THREE.Group();
      if (!isBlack) {
        const x = pianoStartX + wIdx * whiteKeyStep;
        pivot.position.set(x, 0.06, -1.0);
        const mesh = new THREE.Mesh(
          whiteGeo,
          new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.25, metalness: 0.08, emissive: colHex, emissiveIntensity: 0 })
        );
        mesh.userData = { midi: m };
        pivot.add(mesh);
        this.whiteKeyMeshes.push(mesh);
        const gMesh = new THREE.Mesh(
          glowRingGeo,
          new THREE.MeshBasicMaterial({ map: this.glowTex, color: colHex, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false })
        );
        gMesh.rotation.x = -Math.PI / 2;
        gMesh.position.set(x, 0.09, -0.8);
        pianoGroup.add(gMesh);
        this.keyMap.set(m, { pivot, mesh, isBlack: false, x, pressAmt: 0, lastPressAmt: 0, targetPress: 0, manualHold: false, glowMesh: gMesh });
        wIdx++;
      } else {
        const x = pianoStartX + (wIdx - 0.5) * whiteKeyStep;
        pivot.position.set(x, 0.19, -1.0);
        const mesh = new THREE.Mesh(
          blackGeo,
          new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.35, metalness: 0.25, emissive: colHex, emissiveIntensity: 0 })
        );
        mesh.userData = { midi: m };
        pivot.add(mesh);
        this.blackKeyMeshes.push(mesh);
        const gMesh = new THREE.Mesh(
          glowRingGeo,
          new THREE.MeshBasicMaterial({ map: this.glowTex, color: colHex, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false })
        );
        gMesh.rotation.x = -Math.PI / 2;
        gMesh.position.set(x, 0.22, -0.8);
        pianoGroup.add(gMesh);
        this.keyMap.set(m, { pivot, mesh, isBlack: true, x, pressAmt: 0, lastPressAmt: 0, targetPress: 0, manualHold: false, glowMesh: gMesh });
      }
      pianoGroup.add(pivot);
    }
  }

  _buildPianoBars() {
    this.MAX_PIANO_BARS = 512;
    const barShaderMat = new THREE.ShaderMaterial({
      vertexShader: `
        varying vec2 vUv; varying vec3 vColor;
        void main() {
          vUv = uv;
          #ifdef USE_INSTANCING_COLOR
            vColor = instanceColor;
          #else
            vColor = vec3(0.22, 0.74, 0.97);
          #endif
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec2 vUv; varying vec3 vColor;
        void main() {
          vec3 topCol = vColor * 0.42 + vec3(0.08, 0.04, 0.22);
          vec3 botCol = mix(vColor, vec3(1.0), 0.45);
          vec3 col = mix(botCol, topCol, smoothstep(0.0, 1.0, vUv.y));
          float edge = smoothstep(0.0, 0.12, vUv.x) * smoothstep(1.0, 0.88, vUv.x);
          col += vColor * (1.0 - edge) * 0.35;
          float tip = 1.0 - smoothstep(0.0, 0.14, vUv.y);
          col += vec3(0.65, 0.92, 1.0) * tip * 0.55;
          gl_FragColor = vec4(col, 0.92);
        }
      `,
      transparent: true,
      depthWrite: false
    });
    this.pianoBarsInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 0.16), barShaderMat, this.MAX_PIANO_BARS);
    this.pianoBarsInst.count = 0;
    this.pianoBarsInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.pianoBarsInst.frustumCulled = false;
    this.dummyObj.scale.set(0, 0, 0);
    this.dummyObj.updateMatrix();
    for (let i = 0; i < this.MAX_PIANO_BARS; i++) {
      this.pianoBarsInst.setMatrixAt(i, this.dummyObj.matrix);
      this.pianoBarsInst.setColorAt(i, this.initColor);
    }
    this.scene.add(this.pianoBarsInst);
  }

  _buildFretboard(numStrings, neckW, neckLen, woodColor, stringColors, pos, rot) {
    const group = new THREE.Group();
    group.position.set(pos[0], pos[1], pos[2]);
    group.rotation.set(rot[0], rot[1], rot[2]);
    this.scene.add(group);

    const neck = new THREE.Mesh(
      new THREE.BoxGeometry(neckW, 0.15, neckLen),
      new THREE.MeshStandardMaterial({ color: woodColor, roughness: 0.48, metalness: 0.22 })
    );
    neck.position.set(0, -0.075, -neckLen / 2 + 1.0);
    group.add(neck);

    const fretMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.85, roughness: 0.2 });
    for (let f = 0; f <= 12; f++) {
      const z = 0.85 - f * (neckLen / 13);
      const fb = new THREE.Mesh(new THREE.BoxGeometry(neckW - 0.08, 0.028, 0.03), fretMat);
      fb.position.set(0, 0.014, z);
      group.add(fb);
    }

    const strings = [];
    for (let s = 0; s < numStrings; s++) {
      const sx = -neckW / 2 + 0.2 + s * ((neckW - 0.4) / Math.max(1, numStrings - 1));
      const r = (numStrings === 4 ? 0.034 : 0.022) - s * 0.0022;
      const sGeo = new THREE.CylinderGeometry(r, r, neckLen, 8);
      sGeo.rotateX(Math.PI / 2);
      const sMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.9, roughness: 0.15, emissive: stringColors[s], emissiveIntensity: 0.15 });
      const sMesh = new THREE.Mesh(sGeo, sMat);
      sMesh.position.set(sx, 0.055, -neckLen / 2 + 1.0);
      group.add(sMesh);
      const hitMarker = new THREE.Mesh(
        new THREE.SphereGeometry(0.13, 10, 10),
        new THREE.MeshBasicMaterial({ color: stringColors[s], transparent: true, opacity: 0, blending: THREE.AdditiveBlending })
      );
      hitMarker.position.set(sx, 0.09, 0.85);
      group.add(hitMarker);
      strings.push({ mesh: sMesh, mat: sMat, baseX: sx, vib: 0, hitMarker, color: stringColors[s] });
    }

    const maxBars = 70;
    const barsInst = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.17, 0.09, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 }),
      maxBars
    );
    barsInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    barsInst.frustumCulled = false;
    this.dummyObj.scale.set(0, 0, 0);
    this.dummyObj.updateMatrix();
    for (let i = 0; i < maxBars; i++) {
      barsInst.setMatrixAt(i, this.dummyObj.matrix);
      barsInst.setColorAt(i, new THREE.Color(stringColors[0]));
    }
    group.add(barsInst);
    return { group, strings, barsInst, maxBars, neckLen };
  }

  // NEW: 3D Vocal Resonance Halo & Pitch Arc (Center Back)
  _buildVocalsRig() {
    const group = new THREE.Group();
    group.position.set(0, 2.35, -4.1);
    this.scene.add(group);

    const haloMat = new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.45, blending: THREE.AdditiveBlending });
    this.vocalHalo = new THREE.Mesh(new THREE.TorusGeometry(1.35, 0.045, 12, 48), haloMat);
    group.add(this.vocalHalo);

    const orbMat = new THREE.MeshStandardMaterial({ color: 0xddd6fe, emissive: 0x8b5cf6, emissiveIntensity: 0.35, roughness: 0.15, metalness: 0.4 });
    this.vocalOrb = new THREE.Mesh(new THREE.SphereGeometry(0.28, 20, 20), orbMat);
    group.add(this.vocalOrb);

    this.vocalBars = [];
    for (let i = 0; i < 12; i++) {
      const ang = ((i / 11) - 0.5) * Math.PI * 0.95;
      const x = Math.sin(ang) * 2.3;
      const z = -Math.cos(ang) * 0.55;
      const mat = new THREE.MeshStandardMaterial({ color: 0xc4b5fd, emissive: 0x8b5cf6, emissiveIntensity: 0.18, roughness: 0.25, metalness: 0.5 });
      const mesh = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.65, 10), mat);
      mesh.position.set(x, 0, z);
      group.add(mesh);
      this.vocalBars.push({ mesh, mat, energy: 0 });
    }
    this.vocalEnergy = 0;
    this.vocalPitchNorm = 0.5;
  }

  // Strings / Violin Harp Wave Bridge (Right Front)
  _buildStringsRig() {
    const group = new THREE.Group();
    group.position.set(8.2, 0.45, -1.5);
    group.rotation.y = -0.44;
    this.scene.add(group);

    const strFrameMat = new THREE.MeshStandardMaterial({ color: 0x0f2922, roughness: 0.35, metalness: 0.65 });
    const strBase = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.18, 0.65), strFrameMat);
    strBase.position.set(0, -0.4, 0);
    group.add(strBase);
    const strTop = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.14, 0.4), strFrameMat);
    strTop.position.set(0, 2.9, 0);
    group.add(strTop);
    [-1.2, 1.2].forEach((px) => {
      const p = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.08, 3.3, 10), strFrameMat);
      p.position.set(px, 1.25, 0);
      group.add(p);
    });

    this.violinStrings = [];
    for (let i = 0; i < 8; i++) {
      const x = -0.95 + i * (1.9 / 7);
      const sm = new THREE.MeshStandardMaterial({ color: 0xa7f3d0, emissive: 0x34d399, emissiveIntensity: 0.18, metalness: 0.8, roughness: 0.2 });
      const mesh = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 3.25, 8), sm);
      mesh.position.set(x, 1.25, 0);
      group.add(mesh);
      this.violinStrings.push({ mesh, mat: sm, baseX: x, energy: 0 });
    }
    this.violinBow = new THREE.Mesh(
      new THREE.BoxGeometry(2.7, 0.06, 0.08),
      new THREE.MeshBasicMaterial({ color: 0x6ee7b7, transparent: true, opacity: 0.75 })
    );
    this.violinBow.position.set(0, 1.2, 0.18);
    group.add(this.violinBow);
  }

  // NEW: 3D Golden Brass Horn Bell Array (Left Elevated)
  _buildBrassRig() {
    const group = new THREE.Group();
    group.position.set(-9.1, 3.1, -4.6);
    group.rotation.y = 0.48;
    this.scene.add(group);

    const frame = new THREE.Mesh(
      new THREE.BoxGeometry(3.2, 0.16, 0.4),
      new THREE.MeshStandardMaterial({ color: 0x3b2a0c, roughness: 0.35, metalness: 0.75 })
    );
    frame.position.set(0, -0.5, -0.25);
    group.add(frame);

    this.brassHorns = [];
    for (let i = 0; i < 5; i++) {
      const x = -1.25 + i * 0.625;
      const y = Math.sin((i / 4) * Math.PI) * 0.35;
      const bellMat = new THREE.MeshStandardMaterial({ color: 0xfde047, emissive: 0xeab308, emissiveIntensity: 0.18, roughness: 0.22, metalness: 0.88 });
      const bellGeo = new THREE.CylinderGeometry(0.28, 0.07, 0.72, 16, 1, true);
      bellGeo.rotateX(Math.PI / 2);
      const bell = new THREE.Mesh(bellGeo, bellMat);
      bell.position.set(x, y, 0);
      group.add(bell);

      const waveMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
      const waveRing = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.30, 20), waveMat);
      waveRing.position.set(x, y, 0.42);
      group.add(waveRing);

      this.brassHorns.push({ bell, bellMat, waveRing, waveMat, baseZ: 0, energy: 0 });
    }
  }

  // NEW: 3D Crystal Woodwind / Flute Pipes (Right Elevated)
  _buildWoodwindRig() {
    const group = new THREE.Group();
    group.position.set(9.1, 2.9, -4.5);
    group.rotation.y = -0.48;
    this.scene.add(group);

    const rack = new THREE.Mesh(
      new THREE.BoxGeometry(2.8, 0.14, 0.34),
      new THREE.MeshStandardMaterial({ color: 0x0d3331, roughness: 0.3, metalness: 0.7 })
    );
    rack.position.set(0, -0.35, 0);
    group.add(rack);

    this.flutePipes = [];
    for (let i = 0; i < 8; i++) {
      const x = -1.12 + i * 0.32;
      const h = 2.0 - i * 0.16;
      const mat = new THREE.MeshStandardMaterial({ color: 0x99f6e4, emissive: 0x14b8a6, emissiveIntensity: 0.2, roughness: 0.2, metalness: 0.55 });
      const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.062, h, 12), mat);
      pipe.position.set(x, h / 2 - 0.35, 0);
      group.add(pipe);

      const glowMat = new THREE.MeshBasicMaterial({ color: 0x5eead4, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
      const airPlume = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.03, 0.65, 10), glowMat);
      airPlume.position.set(x, h - 0.1, 0);
      group.add(airPlume);

      this.flutePipes.push({ pipe, mat, airPlume, glowMat, topY: h - 0.1, energy: 0 });
    }
  }

  // Synth Lead Neon Crystal Arch (Top Back)
  _buildSynthRig() {
    const group = new THREE.Group();
    group.position.set(0, 5.2, -6.2);
    this.scene.add(group);
    this.synthBars = [];
    for (let i = 0; i < 16; i++) {
      const x = -6.2 + i * (12.4 / 15);
      const yCurve = Math.sin((i / 15) * Math.PI) * 1.15;
      const mat = new THREE.MeshStandardMaterial({ color: 0xfb7185, emissive: 0xf43f5e, emissiveIntensity: 0.18, roughness: 0.25, metalness: 0.5 });
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.6, 0.28), mat);
      mesh.position.set(x, yCurve, 0);
      group.add(mesh);
      this.synthBars.push({ mesh, mat, baseY: yCurve, energy: 0 });
    }
  }

  // UPGRADED: 7-Piece 3D Drum Kit (Kick, Snare, Hi-Hat, High Tom, Low Tom, Ride, Crash)
  _buildDrumKit() {
    const drumGroup = new THREE.Group();
    drumGroup.position.set(4.8, 0.0, -5.8);
    this.scene.add(drumGroup);
    this.drumParts = {};

    const createPiece = (name, geo, mat, pos, rot) => {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(pos[0], pos[1], pos[2]);
      if (rot) m.rotation.set(rot[0], rot[1], rot[2]);
      drumGroup.add(m);
      const ringMat = new THREE.MeshBasicMaterial({
        color: mat.emissive ? mat.emissive.getHex() : 0xf59e0b,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0,
        blending: THREE.AdditiveBlending
      });
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.5, 0.68, 24), ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(pos[0], 0.05, pos[2]);
      drumGroup.add(ring);
      this.drumParts[name] = { mesh: m, hitAmt: 0, ring, ringMat, baseRotZ: rot ? rot[2] : 0 };
    };

    createPiece('kick',     new THREE.CylinderGeometry(1.08, 1.08, 0.85, 24), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.3, metalness: 0.6, emissive: 0xf97316, emissiveIntensity: 0.18 }), [0, 0.58, 0], [Math.PI / 2, 0, 0]);
    createPiece('snare',    new THREE.CylinderGeometry(0.62, 0.62, 0.34, 20), new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.35, metalness: 0.4, emissive: 0x38bdf8, emissiveIntensity: 0.16 }), [-1.62, 0.85, 0.58], [0.15, 0, 0]);
    createPiece('tom_high', new THREE.CylinderGeometry(0.48, 0.48, 0.38, 18), new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.3, metalness: 0.55, emissive: 0xa855f7, emissiveIntensity: 0.16 }), [-0.58, 1.56, 0.25], [0.35, 0, -0.15]);
    createPiece('tom_low',  new THREE.CylinderGeometry(0.66, 0.66, 0.62, 20), new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.3, metalness: 0.55, emissive: 0xf59e0b, emissiveIntensity: 0.16 }), [1.38, 0.72, 0.48], [0.12, 0, 0.1]);
    createPiece('hihat',    new THREE.CylinderGeometry(0.56, 0.60, 0.04, 20), new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.22, metalness: 0.85, emissive: 0xfde047, emissiveIntensity: 0.16 }), [-2.32, 1.78, 0.12], [0.08, 0, -0.1]);
    createPiece('ride',     new THREE.CylinderGeometry(0.74, 0.78, 0.04, 22), new THREE.MeshStandardMaterial({ color: 0xfde68a, roughness: 0.2, metalness: 0.9, emissive: 0x34d399, emissiveIntensity: 0.15 }), [2.25, 1.68, 0.45], [0.16, 0, 0.18]);
    createPiece('crash',    new THREE.CylinderGeometry(0.84, 0.88, 0.04, 24), new THREE.MeshStandardMaterial({ color: 0xfbbf24, roughness: 0.2, metalness: 0.9, emissive: 0xf43f5e, emissiveIntensity: 0.18 }), [1.72, 2.35, -0.35], [0.22, 0, 0.25]);

    const standMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.85, roughness: 0.25 });
    [
      [-1.62, 0.85, 0.58],
      [-2.32, 1.78, 0.12],
      [1.38, 0.72, 0.48],
      [2.25, 1.68, 0.45],
      [1.72, 2.35, -0.35]
    ].forEach(([sx, sy, sz]) => {
      const h = sy + 0.55;
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.038, h, 8), standMat);
      pole.position.set(sx, h / 2 - 0.55, sz);
      drumGroup.add(pole);
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.30, 0.05, 12), standMat);
      base.position.set(sx, -0.52, sz);
      drumGroup.add(base);
    });
  }

  _buildParticles() {
    this.MAX_PARTICLES = 130;
    this.particlesInst = new THREE.InstancedMesh(
      new THREE.PlaneGeometry(0.18, 0.18),
      new THREE.MeshBasicMaterial({ map: this.glowTex, color: 0xffffff, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }),
      this.MAX_PARTICLES
    );
    this.particlesInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.particlesInst.frustumCulled = false;
    this.scene.add(this.particlesInst);
    this.particles = [];
    this.dummyObj.scale.set(0, 0, 0);
    this.dummyObj.updateMatrix();
    for (let i = 0; i < this.MAX_PARTICLES; i++) {
      this.particles.push({ active: false, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, life: 0, maxLife: 0.6, color: new THREE.Color(0x38bdf8) });
      this.particlesInst.setMatrixAt(i, this.dummyObj.matrix);
      this.particlesInst.setColorAt(i, this.initColor);
    }
    this.partCursor = 0;
  }

  spawnParticles(x, y, z, hexColor, count = 4, ecoMode = false) {
    const n = ecoMode ? Math.max(1, Math.floor(count / 2)) : count;
    for (let i = 0; i < n; i++) {
      const p = this.particles[this.partCursor];
      this.partCursor = (this.partCursor + 1) % this.MAX_PARTICLES;
      p.active = true;
      p.x = x + (Math.random() - 0.5) * 0.25;
      p.y = y + 0.08;
      p.z = z + (Math.random() - 0.5) * 0.25;
      p.vx = (Math.random() - 0.5) * 1.4;
      p.vy = 1.6 + Math.random() * 2.2;
      p.vz = (Math.random() - 0.5) * 1.2;
      p.life = 0;
      p.maxLife = 0.45 + Math.random() * 0.3;
      p.color.setHex(hexColor);
    }
  }

  _setupCameraAndInput() {
    this.camPresets = {
      stage:   { target: new THREE.Vector3(0.0, 1.55, -2.3),  theta: 0.0,   phi: 1.06, baseRadius: 20.5, spanW: 11.4 },
      piano:   { target: new THREE.Vector3(0.0, 1.15, -0.8),  theta: 0.0,   phi: 1.02, baseRadius: 12.2, spanW: 7.4 },
      guitar:  { target: new THREE.Vector3(-7.8, 1.35, -3.5), theta: -0.35, phi: 1.04, baseRadius: 11.4, spanW: 5.5 },
      strings: { target: new THREE.Vector3(7.4, 1.65, -3.6),  theta: 0.38,  phi: 1.04, baseRadius: 11.6, spanW: 5.8 },
      vocals:  { target: new THREE.Vector3(0.0, 2.75, -4.4),  theta: 0.0,   phi: 1.18, baseRadius: 11.0, spanW: 6.2 }
    };
    this.activeCam = 'stage';
    const p0 = this.camPresets.stage;
    this.camCtrl = {
      target: p0.target.clone(),
      desiredTarget: p0.target.clone(),
      theta: p0.theta,
      desiredTheta: p0.theta,
      phi: p0.phi,
      desiredPhi: p0.phi,
      radius: p0.baseRadius,
      desiredRadius: p0.baseRadius
    };
    this.camCtrl.radius = this.camCtrl.desiredRadius = this.computeResponsiveRadius('stage');

    // Multi-touch + mouse orbit, pinch-to-zoom, and tap-to-play 3D piano keys!
    const dom = this.renderer.domElement;
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    const pointers = new Map();
    let tapStart = null;
    let lastPinchDist = 0;

    dom.addEventListener('pointerdown', (e) => {
      dom.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pointers.size === 1) {
        tapStart = { id: e.pointerId, x: e.clientX, y: e.clientY, time: performance.now(), moved: false };
      } else {
        tapStart = null;
        const pts = Array.from(pointers.values());
        lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }
    });

    dom.addEventListener('pointermove', (e) => {
      if (!pointers.has(e.pointerId)) return;
      const prev = pointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (pointers.size === 1) {
        if (tapStart && Math.hypot(e.clientX - tapStart.x, e.clientY - tapStart.y) > 7) {
          tapStart.moved = true;
        }
        this.camCtrl.desiredTheta -= dx * 0.0055;
        this.camCtrl.desiredPhi = Math.max(0.32, Math.min(1.48, this.camCtrl.desiredPhi - dy * 0.0055));
      } else if (pointers.size === 2) {
        const pts = Array.from(pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (lastPinchDist > 0) {
          const delta = lastPinchDist - dist;
          this.camCtrl.desiredRadius = Math.max(6, Math.min(42, this.camCtrl.desiredRadius + delta * 0.045));
        }
        lastPinchDist = dist;
      }
    });

    const onPointerEnd = (e) => {
      const wasTap = tapStart && tapStart.id === e.pointerId && !tapStart.moved && performance.now() - tapStart.time < 320;
      pointers.delete(e.pointerId);
      if (pointers.size < 2) lastPinchDist = 0;
      if (wasTap) {
        const rect = dom.getBoundingClientRect();
        pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointerNdc, this.camera);
        const hits = raycaster.intersectObjects([...this.blackKeyMeshes, ...this.whiteKeyMeshes]);
        if (hits.length > 0 && this.onManualKeyPress) {
          this.onManualKeyPress(hits[0].object.userData.midi);
        }
      }
      if (pointers.size === 0) tapStart = null;
    };

    dom.addEventListener('pointerup', onPointerEnd);
    dom.addEventListener('pointercancel', onPointerEnd);

    dom.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.camCtrl.desiredRadius = Math.max(6, Math.min(42, this.camCtrl.desiredRadius + e.deltaY * 0.015));
    }, { passive: false });
  }

  /**
   * Frustum-exact camera distance calculator: fits all 9 instruments cleanly in
   * narrow mobile portrait (e.g. 9:19.5), tablet 4:3, desktop 16:9, AND short mobile landscape!
   */
  computeResponsiveRadius(camKey) {
    const p = this.camPresets[camKey] || this.camPresets.stage;
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    const aspect = w / h;
    const tanHalfV = Math.tan(THREE.MathUtils.degToRad(this.camera.fov * 0.5));
    const tanHalfH = tanHalfV * aspect;

    // Fit stage width accurately on portrait screens without cutting off guitar/brass/strings/flute
    const widthDist = p.spanW / Math.max(0.16, tanHalfH);
    let r = Math.max(p.baseRadius, widthDist * 0.96);

    // On ultra-short mobile landscape (height < 520px), pull back slightly so top arch + piano sit comfortably between slim bars
    if (h < 520 && aspect > 1.45) {
      r = Math.max(r, p.baseRadius * 1.06);
    }
    return Math.min(38, r);
  }

  setCameraPreset(camKey) {
    const p = this.camPresets[camKey];
    if (!p) return;
    this.activeCam = camKey;
    const isPortrait = window.innerWidth < window.innerHeight;
    this.camCtrl.desiredTarget.copy(p.target);
    if (isPortrait && camKey === 'stage') {
      // Slightly higher framing in portrait so stage sits cleanly centered above bottom transport bar
      this.camCtrl.desiredTarget.y = p.target.y + 0.55;
      this.camCtrl.desiredPhi = Math.max(0.88, p.phi - 0.08);
    } else {
      this.camCtrl.desiredPhi = p.phi;
    }
    this.camCtrl.desiredTheta = p.theta;
    this.camCtrl.desiredRadius = this.computeResponsiveRadius(camKey);
  }

  setEcoMode(ecoMode) {
    this.renderer.setPixelRatio(ecoMode ? 1.0 : Math.min(window.devicePixelRatio || 1, 1.5));
  }

  resize() {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.setCameraPreset(this.activeCam);
  }

  triggerManualKeyVisual(midi, ecoMode = false) {
    const k = this.keyMap.get(midi);
    if (!k) return;
    k.manualHold = true;
    this.spawnParticles(k.x, k.isBlack ? 0.25 : 0.12, -0.75, k.isBlack ? 0xe879f9 : 0x38bdf8, 5, ecoMode);
    clearTimeout(this.manualKeyTimers.get(midi));
    this.manualKeyTimers.set(midi, setTimeout(() => { k.manualHold = false; }, 220));
  }

  _getPianoBarColor(midi) {
    if (midi < 48) return 0xf59e0b;
    if (midi < 65) return 0x38bdf8;
    return 0x818cf8;
  }

  _updateFretboardRig(rig, notesList, audible, state, t, gSpeed, now, dt, triggerAudio) {
    let barCount = 0;
    let hitNow = false;
    if (audible && notesList.length > 0) {
      const startIdx = lowerBoundByMaxEnd(notesList, t - 0.05);
      for (let i = startIdx; i < notesList.length; i++) {
        const n = notesList[i];
        if (n.time > t + 3.0) break;
        const endT = n.time + (n.duration || 0.2);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          triggerAudio(n);
          const str = rig.strings[n.string];
          if (str) str.vib = 1.0;
        }
        const str = rig.strings[n.string];
        if (!str) continue;
        if (t >= n.time && t <= endT) {
          hitNow = true;
          str.vib = Math.max(str.vib, 0.78);
        }
        if (state.viewMode === '3d' && barCount < rig.maxBars) {
          const vs = Math.max(n.time, t);
          const vd = endT - vs;
          if (vd > 0.01) {
            const barL = Math.max(0.2, vd * gSpeed);
            const frontZ = 0.85 - (vs - t) * gSpeed;
            const centerZ = frontZ - barL / 2;
            if (centerZ > -rig.neckLen + 1.0) {
              this.dummyObj.position.set(str.baseX, 0.13, centerZ);
              this.dummyObj.rotation.set(0, 0, 0);
              this.dummyObj.scale.set(1, 1, barL);
              this.dummyObj.updateMatrix();
              rig.barsInst.setMatrixAt(barCount, this.dummyObj.matrix);
              this.tempColor.setHex(str.color);
              rig.barsInst.setColorAt(barCount, this.tempColor);
              barCount++;
            }
          }
        }
      }
    }
    if (state.viewMode === '3d') {
      rig.barsInst.count = barCount;
      rig.barsInst.instanceMatrix.needsUpdate = true;
      if (rig.barsInst.instanceColor && barCount > 0) rig.barsInst.instanceColor.needsUpdate = true;
      for (let s = 0; s < rig.strings.length; s++) {
        const str = rig.strings[s];
        str.vib = Math.max(0, str.vib - dt * 3.8);
        str.mesh.position.x = str.baseX + Math.sin(now * 0.08 + s) * str.vib * 0.032;
        str.mat.emissiveIntensity = 0.15 + str.vib * 1.45;
        str.hitMarker.material.opacity = str.vib * 0.88;
        str.hitMarker.scale.setScalar(0.8 + str.vib * 0.85);
      }
    }
    return hitNow;
  }

  /**
   * Advances note triggers & 3D stage animation; returns `hitFlags` for all 9 instruments.
   */
  updateAndRender(state, now, dt, isTrackAudible, onTriggerNote, liveFreqBins, streamAnalyser) {
    const t = state.currentTime;
    const speed = state.fallSpeed;
    const hitFlags = {
      piano: false,
      guitar: false,
      bass: false,
      vocals: false,
      strings: false,
      brass: false,
      woodwind: false,
      synth: false,
      drums: false
    };

    for (const k of this.keyMap.values()) k.targetPress = k.manualHold ? 1 : 0;

    // Video Stream live FFT mode
    if (state.playing && state.sourceMode === 'videoStream' && streamAnalyser && liveFreqBins) {
      streamAnalyser.getByteFrequencyData(liveFreqBins);
      if ((liveFreqBins[2] + liveFreqBins[3]) / 2 > 175 && isTrackAudible('drums')) {
        this.drumParts.kick.hitAmt = 1;
        hitFlags.drums = true;
      }
      for (let b = 6; b < 90; b += 2) {
        if (liveFreqBins[b] > 165 && isTrackAudible('piano')) {
          const m = MIDI_MIN + Math.floor(((b - 6) / 84) * (MIDI_MAX - MIDI_MIN));
          const k = this.keyMap.get(m);
          if (k) { k.targetPress = 1; hitFlags.piano = true; }
        }
      }
    }

    // 1. Piano (O(log N) max-end binary-search window + per-frame particle cap for Rush E)
    let pBarCount = 0;
    let frameParticleBudget = state.ecoMode ? 3 : 8;
    const lookAhead = 15.0 / speed;
    const keyHitY = 0.25;
    if (isTrackAudible('piano') && state.notes.piano.length > 0) {
      const pNotes = state.notes.piano;
      const pStart = lowerBoundByMaxEnd(pNotes, t - 0.05);
      for (let i = pStart; i < pNotes.length; i++) {
        const n = pNotes[i];
        if (n.time > t + lookAhead) break;
        const endT = n.time + (n.duration || 0.2);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          onTriggerNote('piano', n);
          if (state.viewMode === '3d' && frameParticleBudget > 0) {
            const k = this.keyMap.get(n.midi);
            if (k) {
              const burst = Math.min(frameParticleBudget, state.ecoMode ? 1 : 2);
              this.spawnParticles(k.x, k.isBlack ? 0.28 : 0.14, -0.82, this._getPianoBarColor(n.midi), burst, state.ecoMode);
              frameParticleBudget -= burst;
            }
          }
        }
        const k = this.keyMap.get(n.midi);
        if (!k) continue;
        if (t >= n.time && t <= endT) { k.targetPress = 1; hitFlags.piano = true; }
        if (state.viewMode === '3d' && pBarCount < this.MAX_PIANO_BARS) {
          const vs = Math.max(n.time, t);
          const vd = endT - vs;
          if (vd > 0.01) {
            const barH = Math.max(0.12, vd * speed);
            const centerY = keyHitY + (vs - t) * speed + barH / 2;
            this.dummyObj.position.set(k.x, centerY, -1.02);
            this.dummyObj.rotation.set(0, 0, 0);
            this.dummyObj.scale.set(k.isBlack ? this.blackKeyW * 0.88 : this.whiteKeyW * 0.82, barH, 1);
            this.dummyObj.updateMatrix();
            this.pianoBarsInst.setMatrixAt(pBarCount, this.dummyObj.matrix);
            this.tempColor.setHex(this._getPianoBarColor(n.midi));
            this.pianoBarsInst.setColorAt(pBarCount, this.tempColor);
            pBarCount++;
          }
        }
      }
    }

    // 2. Electric Guitar & 3. Bass
    hitFlags.guitar = this._updateFretboardRig(this.guitarRig, state.notes.guitar, isTrackAudible('guitar'), state, t, speed * 0.68, now, dt, (n) => onTriggerNote('guitar', n));
    hitFlags.bass = this._updateFretboardRig(this.bassRig, state.notes.bass, isTrackAudible('bass'), state, t, speed * 0.65, now, dt, (n) => onTriggerNote('bass', n));

    // 4. Vocals
    if (isTrackAudible('vocals') && state.notes.vocals.length > 0) {
      const vNotes = state.notes.vocals;
      for (let i = lowerBoundByMaxEnd(vNotes, t - 0.05); i < vNotes.length; i++) {
        const n = vNotes[i];
        if (n.time > t + 0.15) break;
        const endT = n.time + (n.duration || 0.25);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          onTriggerNote('vocals', n);
        }
        if (t >= n.time && t <= endT) {
          hitFlags.vocals = true;
          this.vocalEnergy = 1.0;
          const norm = Math.max(0, Math.min(1, (n.midi - 48) / 40));
          this.vocalPitchNorm += (norm - this.vocalPitchNorm) * 0.35;
          const idx = Math.min(this.vocalBars.length - 1, Math.floor(norm * this.vocalBars.length));
          this.vocalBars[idx].energy = 1.0;
          if (idx > 0) this.vocalBars[idx - 1].energy = Math.max(this.vocalBars[idx - 1].energy, 0.55);
          if (idx + 1 < this.vocalBars.length) this.vocalBars[idx + 1].energy = Math.max(this.vocalBars[idx + 1].energy, 0.55);
        }
      }
    }

    // 5. Strings
    if (isTrackAudible('strings') && state.notes.strings.length > 0) {
      const sNotes = state.notes.strings;
      for (let i = lowerBoundByMaxEnd(sNotes, t - 0.05); i < sNotes.length; i++) {
        const n = sNotes[i];
        if (n.time > t + 0.15) break;
        const endT = n.time + (n.duration || 0.3);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          onTriggerNote('strings', n);
        }
        if (t >= n.time && t <= endT) {
          hitFlags.strings = true;
          const sIdx = Math.abs(n.midi) % this.violinStrings.length;
          this.violinStrings[sIdx].energy = 1.0;
        }
      }
    }

    // 6. Brass
    if (isTrackAudible('brass') && state.notes.brass.length > 0) {
      const bNotes = state.notes.brass;
      for (let i = lowerBoundByMaxEnd(bNotes, t - 0.05); i < bNotes.length; i++) {
        const n = bNotes[i];
        if (n.time > t + 0.15) break;
        const endT = n.time + (n.duration || 0.25);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          onTriggerNote('brass', n);
        }
        if (t >= n.time && t <= endT) {
          hitFlags.brass = true;
          const hIdx = Math.max(0, Math.min(this.brassHorns.length - 1, Math.floor(((n.midi - 50) / 34) * this.brassHorns.length)));
          this.brassHorns[hIdx].energy = 1.0;
        }
      }
    }

    // 7. Woodwind / Flute
    if (isTrackAudible('woodwind') && state.notes.woodwind.length > 0) {
      const wNotes = state.notes.woodwind;
      for (let i = lowerBoundByMaxEnd(wNotes, t - 0.05); i < wNotes.length; i++) {
        const n = wNotes[i];
        if (n.time > t + 0.15) break;
        const endT = n.time + (n.duration || 0.25);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          onTriggerNote('woodwind', n);
        }
        if (t >= n.time && t <= endT) {
          hitFlags.woodwind = true;
          const pIdx = Math.max(0, Math.min(this.flutePipes.length - 1, Math.floor(((n.midi - 60) / 36) * this.flutePipes.length)));
          this.flutePipes[pIdx].energy = 1.0;
        }
      }
    }

    // 8. Synth Lead
    if (isTrackAudible('synth') && state.notes.synth.length > 0) {
      const syNotes = state.notes.synth;
      for (let i = lowerBoundByMaxEnd(syNotes, t - 0.05); i < syNotes.length; i++) {
        const n = syNotes[i];
        if (n.time > t + 0.15) break;
        const endT = n.time + (n.duration || 0.25);
        if (endT < t - 0.05) continue;
        if (state.playing && !n.played && t >= n.time) {
          n.played = true;
          onTriggerNote('synth', n);
        }
        if (t >= n.time && t <= endT) {
          hitFlags.synth = true;
          const bIdx = Math.max(0, Math.min(this.synthBars.length - 1, Math.floor(((n.midi - 48) / 48) * this.synthBars.length)));
          this.synthBars[bIdx].energy = 1.0;
        }
      }
    }

    // 9. Drums (7-piece kit, O(log N) binary-search window)
    if (isTrackAudible('drums') && state.notes.drums.length > 0) {
      const dNotes = state.notes.drums;
      for (let i = lowerBoundNoteTime(dNotes, t - 0.22); i < dNotes.length; i++) {
        const d = dNotes[i];
        if (d.time > t + 0.05) break;
        if (state.playing && !d.played && t >= d.time && t <= d.time + 0.18) {
          d.played = true;
          onTriggerNote('drums', d);
          const part = this.drumParts[d.type] || this.drumParts.hihat;
          if (part) part.hitAmt = 1.0;
          hitFlags.drums = true;
        }
      }
    }

    if (state.viewMode !== '3d' || this.contextLost) return hitFlags;

    // --- 3D Visual Updates ---
    this.pianoBarsInst.count = pBarCount;
    this.pianoBarsInst.instanceMatrix.needsUpdate = true;
    if (this.pianoBarsInst.instanceColor && pBarCount > 0) this.pianoBarsInst.instanceColor.needsUpdate = true;

    // Dirty-checked piano keys: skip material/transform writes for idle keys!
    const keyLerp = Math.min(1, dt * 24);
    for (const k of this.keyMap.values()) {
      if (k.targetPress === 0 && k.pressAmt === 0 && k.lastPressAmt === 0) continue;
      let next = k.pressAmt + (k.targetPress - k.pressAmt) * keyLerp;
      if (k.targetPress === 0 && next < 0.002) next = 0;
      else if (k.targetPress === 1 && next > 0.998) next = 1;
      if (Math.abs(next - k.lastPressAmt) < 0.001) {
        k.pressAmt = next;
        continue;
      }
      k.pressAmt = next;
      k.lastPressAmt = next;
      k.pivot.rotation.x = next * (k.isBlack ? 0.085 : 0.072);
      k.mesh.material.emissiveIntensity = next * 0.9;
      k.glowMesh.material.opacity = next * 0.9;
      k.glowMesh.scale.setScalar(0.8 + next * 0.7);
    }

    // Vocals animation
    this.vocalEnergy = Math.max(0, this.vocalEnergy - dt * 3.2);
    this.vocalOrb.position.y = (this.vocalPitchNorm - 0.5) * 1.45;
    this.vocalOrb.scale.setScalar(0.9 + this.vocalEnergy * 0.65);
    this.vocalOrb.material.emissiveIntensity = 0.3 + this.vocalEnergy * 2.2;
    this.vocalHalo.scale.setScalar(0.95 + this.vocalEnergy * 0.28);
    this.vocalHalo.rotation.z = now * 0.0008;
    this.vocalHalo.material.opacity = 0.3 + this.vocalEnergy * 0.62;
    this.vocalBars.forEach((vb) => {
      vb.energy = Math.max(0, vb.energy - dt * 3.8);
      vb.mesh.scale.set(1, 0.8 + vb.energy * 2.6, 1);
      vb.mat.emissiveIntensity = 0.18 + vb.energy * 1.9;
    });

    // Strings animation
    this.violinStrings.forEach((vs, idx) => {
      vs.energy = Math.max(0, vs.energy - dt * 3.0);
      vs.mesh.position.x = vs.baseX + Math.sin(now * 0.07 + idx) * vs.energy * 0.04;
      vs.mat.emissiveIntensity = 0.18 + vs.energy * 1.8;
    });
    this.violinBow.position.x = Math.sin(now * 0.004) * (hitFlags.strings ? 0.75 : 0.15);
    this.violinBow.material.opacity = hitFlags.strings ? 0.92 : 0.35;

    // Brass horns animation
    this.brassHorns.forEach((bh) => {
      bh.energy = Math.max(0, bh.energy - dt * 3.6);
      const s = 1 + bh.energy * 0.24;
      bh.bell.scale.set(s, s, 1 + bh.energy * 0.16);
      bh.bellMat.emissiveIntensity = 0.18 + bh.energy * 2.2;
      bh.waveRing.position.z = 0.42 + (1 - bh.energy) * 1.1;
      bh.waveRing.scale.setScalar(0.85 + (1 - bh.energy) * 1.9);
      bh.waveMat.opacity = bh.energy * 0.85;
    });

    // Woodwind / Flute animation
    this.flutePipes.forEach((fp) => {
      fp.energy = Math.max(0, fp.energy - dt * 3.4);
      fp.mat.emissiveIntensity = 0.2 + fp.energy * 2.0;
      fp.airPlume.position.y = fp.topY + fp.energy * 0.45;
      fp.airPlume.scale.set(1 + fp.energy * 0.4, 0.4 + fp.energy * 1.4, 1 + fp.energy * 0.4);
      fp.glowMat.opacity = fp.energy * 0.85;
    });

    // Synth bars animation
    this.synthBars.forEach((sb) => {
      sb.energy = Math.max(0, sb.energy - dt * 3.5);
      sb.mesh.scale.set(1, 1 + sb.energy * 2.8, 1);
      sb.mat.emissiveIntensity = 0.18 + sb.energy * 2.0;
    });

    // 7-piece Drum Kit animation
    for (const [name, p] of Object.entries(this.drumParts)) {
      p.hitAmt = Math.max(0, p.hitAmt - dt * 4.5);
      const s = 1 + p.hitAmt * 0.15;
      p.mesh.scale.set(s, s, s);
      p.mesh.material.emissiveIntensity = 0.16 + p.hitAmt * 1.8;
      if (name === 'crash' || name === 'hihat' || name === 'ride') {
        p.mesh.rotation.z = p.baseRotZ + Math.sin(now * 0.04) * p.hitAmt * 0.18;
      }
      p.ring.scale.setScalar(1 + (1 - p.hitAmt) * 2.5);
      p.ringMat.opacity = p.hitAmt * 0.78;
    }

    this.rimAmber.intensity = 3.8 + this.drumParts.kick.hitAmt * 4.5 + (hitFlags.brass ? 2.2 : 0);
    this.rimCyan.intensity = 5.0 + (hitFlags.piano ? 2.0 : 0);
    this.rimMagenta.intensity = 4.0 + (hitFlags.guitar ? 2.5 : 0);
    this.rimEmerald.intensity = 3.6 + (hitFlags.strings || hitFlags.woodwind ? 2.6 : 0);
    this.rimViolet.intensity = 3.0 + this.vocalEnergy * 4.2;

    // Particles update (skip GPU upload when 0 active particles)
    let anyParticles = false;
    for (let i = 0; i < this.MAX_PARTICLES; i++) {
      const p = this.particles[i];
      if (!p.active) continue;
      anyParticles = true;
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.active = false;
        this.dummyObj.scale.set(0, 0, 0);
        this.dummyObj.updateMatrix();
        this.particlesInst.setMatrixAt(i, this.dummyObj.matrix);
        continue;
      }
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z += p.vz * dt;
      p.vy -= 3.6 * dt;
      const sc = Math.max(0.01, 1 - p.life / p.maxLife);
      this.dummyObj.position.set(p.x, p.y, p.z);
      this.dummyObj.quaternion.copy(this.camera.quaternion);
      this.dummyObj.scale.set(sc, sc, sc);
      this.dummyObj.updateMatrix();
      this.particlesInst.setMatrixAt(i, this.dummyObj.matrix);
      this.particlesInst.setColorAt(i, p.color);
    }
    if (anyParticles) {
      this.particlesInst.instanceMatrix.needsUpdate = true;
      if (this.particlesInst.instanceColor) this.particlesInst.instanceColor.needsUpdate = true;
    }

    this.applyCamera(dt);
    this.renderer.render(this.scene, this.camera);
    return hitFlags;
  }

  applyCamera(dt) {
    const lerp = 1 - Math.exp(-6.5 * dt);
    this.camCtrl.target.lerp(this.camCtrl.desiredTarget, lerp);
    this.camCtrl.theta += (this.camCtrl.desiredTheta - this.camCtrl.theta) * lerp;
    this.camCtrl.phi += (this.camCtrl.desiredPhi - this.camCtrl.phi) * lerp;
    this.camCtrl.radius += (this.camCtrl.desiredRadius - this.camCtrl.radius) * lerp;

    const x = this.camCtrl.target.x + this.camCtrl.radius * Math.sin(this.camCtrl.phi) * Math.sin(this.camCtrl.theta);
    const y = this.camCtrl.target.y + this.camCtrl.radius * Math.cos(this.camCtrl.phi);
    const z = this.camCtrl.target.z + this.camCtrl.radius * Math.sin(this.camCtrl.phi) * Math.cos(this.camCtrl.theta);
    this.camera.position.set(x, Math.max(0.75, y), z);
    this.camera.lookAt(this.camCtrl.target);
  }
}
