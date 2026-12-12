/* 三维视图。运动学在 arm_kinematics.js。
 * 逆运动学由 viewer/ik_server.py 计算，页面上的「求解」会调用 /api/ik。
 * arm-ready 之后也可以使用 window.arm：
 *   arm.getChassis()              [x_mm, y_mm, yaw_deg]
 *   arm.getJoints()
 *   arm.forward()                 世界系，用当前底盘和关节
 *   arm.jacobian(q, "pM")         3×9，列是 x、y、yaw(rad)、q1…q6
 *   arm.setChassis([x, y, yaw])
 *   arm.setJoints(q)
 *   arm.setSegment([x, y, z, nx, ny, length], zSign)
 */
(function () {
  const K = window.ArmKinematics;
  const stage = document.getElementById("stage");
  const panel = document.getElementById("panel");

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdfe6ee);
  const camera = new THREE.PerspectiveCamera(38, 1, 1, 8000);
  camera.up.set(0, 0, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  stage.prepend(renderer.domElement);

  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const sun = new THREE.DirectionalLight(0xffffff, 0.85);
  sun.position.set(280, -460, 720);
  scene.add(sun);
  const fill = new THREE.DirectionalLight(0xd6e4f0, 0.35);
  fill.position.set(-320, 280, 180);
  scene.add(fill);

  const grid = new THREE.GridHelper(1600, 32, 0x9aafc0, 0xc5d0da);
  grid.rotation.x = Math.PI / 2;
  scene.add(grid);
  scene.add(new THREE.AxesHelper(90));

  function metal(color) {
    return new THREE.MeshStandardMaterial({ color: color, roughness: 0.38, metalness: 0.16 });
  }

  const chassis = new THREE.Group();
  scene.add(chassis);
  const deck = new THREE.Mesh(new THREE.BoxGeometry(120, 265, 8), metal(0x243447));
  deck.position.z = 4;
  chassis.add(deck);
  const nose = new THREE.Mesh(new THREE.BoxGeometry(18, 36, 6), metal(0x1f4e79));
  nose.position.set(0, 150, 9);
  chassis.add(nose);

  function makeWheel(sign) {
    const group = new THREE.Group();
    const hub = new THREE.Mesh(
      new THREE.CylinderGeometry(K.WHEEL_ROLL_RADIUS, K.WHEEL_ROLL_RADIUS, K.WHEEL_WIDTH, 32),
      metal(0x2c3e50)
    );
    hub.rotation.z = -Math.PI / 2;
    group.add(hub);
    const axle = new THREE.Vector3(1, 0, 0);
    const up = new THREE.Vector3(0, 1, 0);
    for (let i = 0; i < K.ROLLER_NUM; i++) {
      const angle = (i / K.ROLLER_NUM) * Math.PI * 2;
      const roller = new THREE.Mesh(
        new THREE.CylinderGeometry(3.4, 3.4, K.WHEEL_WIDTH, 8),
        metal(0xb7c0c8)
      );
      const tread = K.WHEEL_ROLL_RADIUS - 1.2;
      roller.position.set(0, Math.sin(angle) * tread, Math.cos(angle) * tread);
      const tangent = new THREE.Vector3(0, Math.cos(angle), -Math.sin(angle));
      const axis = axle.clone().multiplyScalar(Math.SQRT1_2).add(tangent.multiplyScalar(Math.SQRT1_2 * sign));
      roller.quaternion.setFromUnitVectors(up, axis.normalize());
      group.add(roller);
    }
    return group;
  }

  K.WHEEL_CONTACTS.forEach(function (point, index) {
    const wheel = makeWheel(K.ROLLER_SIGN[index]);
    wheel.position.set(point[0], point[1], K.WHEEL_AXIS_Z);
    chassis.add(wheel);
  });
  const holeGeo = new THREE.SphereGeometry(4.5, 14, 10);
  const holeMat = metal(0xf4d03f);
  K.BASE_HOLES.forEach(function (point) {
    const hole = new THREE.Mesh(holeGeo, holeMat);
    hole.position.set(point[0], point[1], 9);
    chassis.add(hole);
  });
  const mountHeight = K.Q1_IN_CHASSIS[2] - 8;
  const mount = new THREE.Mesh(
    new THREE.CylinderGeometry(20, 24, mountHeight, 28),
    metal(0x1b2d3f)
  );
  mount.rotation.x = Math.PI / 2;
  mount.position.set(K.Q1_IN_CHASSIS[0], K.Q1_IN_CHASSIS[1], 8 + mountHeight / 2);
  chassis.add(mount);

  const linkMat = metal(0x1f4e79);
  const jointMat = metal(0xf4f7fa);
  const leftMat = metal(0xd35400);
  const rightMat = metal(0x1e8449);
  const centerMat = new THREE.MeshStandardMaterial({
    color: 0xf5b041,
    roughness: 0.32,
    metalness: 0.08,
    emissive: 0x8a5a10,
    emissiveIntensity: 0.18,
  });
  const Y_AXIS = new THREE.Vector3(0, 1, 0);
  const linkGeo = new THREE.CylinderGeometry(4.4, 4.4, 1, 18);
  const jointGeo = new THREE.SphereGeometry(7.2, 22, 16);
  const tipGeo = new THREE.SphereGeometry(6.2, 20, 14);

  function makeLink(material) {
    const mesh = new THREE.Mesh(linkGeo, material);
    scene.add(mesh);
    return mesh;
  }

  const armLinks = [0, 1, 2, 3, 4].map(function () {
    return makeLink(linkMat);
  });
  const leftLink = makeLink(leftMat);
  const rightLink = makeLink(rightMat);
  const joints = [0, 1, 2, 3, 4].map(function () {
    const mesh = new THREE.Mesh(jointGeo, jointMat);
    scene.add(mesh);
    return mesh;
  });
  const leftTip = new THREE.Mesh(tipGeo, leftMat);
  const rightTip = new THREE.Mesh(tipGeo, rightMat);
  const centerTip = new THREE.Mesh(new THREE.SphereGeometry(4.2, 16, 12), centerMat);
  scene.add(leftTip, rightTip, centerTip);

  function ghost(color) {
    return new THREE.MeshStandardMaterial({
      color: color,
      roughness: 0.4,
      transparent: true,
      opacity: 0.45,
    });
  }
  const targetLeft = new THREE.Mesh(new THREE.SphereGeometry(8, 16, 12), ghost(0xd35400));
  const targetRight = new THREE.Mesh(new THREE.SphereGeometry(8, 16, 12), ghost(0x1e8449));
  function makeLine(color) {
    return new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: color })
    );
  }
  const targetLine = makeLine(0x6c3483);
  const errorLeft = makeLine(0xd35400);
  const errorRight = makeLine(0x1e8449);
  scene.add(targetLeft, targetRight, targetLine, errorLeft, errorRight);

  const axisLines = [];
  ["#c0392b", "#1f4e79", "#1f4e79", "#1f4e79", "#1a5276"].forEach(function (color) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(6), 3));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: color }));
    line.visible = false;
    scene.add(line);
    axisLines.push(line);
  });

  const look = new THREE.Vector3(0, 40, 240);
  let radius = 1280;
  let theta = -0.55;
  let phi = 1.12;

  function updateCamera() {
    const sp = Math.sin(phi);
    camera.position.set(
      look.x + radius * sp * Math.cos(theta),
      look.y + radius * sp * Math.sin(theta),
      look.z + radius * Math.cos(phi)
    );
    camera.up.set(0, 0, 1);
    camera.lookAt(look);
  }

  function resize() {
    const w = stage.clientWidth || 1;
    const h = stage.clientHeight || 1;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    draw();
  }

  let queued = 0;
  function draw() {
    if (queued) return;
    queued = requestAnimationFrame(function () {
      queued = 0;
      renderer.render(scene, camera);
    });
  }

  const homePose = K.worldPose([0, 0, 0, 0, 0, 0], [0, 0, 0]);
  const state = {
    q: [0, 0, 0, 0, 0, 0],
    base: [0, 0, 0],
    segment: K.segmentFromContacts(homePose.pL, homePose.pR),
    showAxes: false,
  };
  const listeners = new Set();

  function fmt(v) {
    return (Math.round(v * 10) / 10).toFixed(1);
  }

  function fmtVec(v) {
    return fmt(v[0]) + "  " + fmt(v[1]) + "  " + fmt(v[2]);
  }

  function placeLink(mesh, a, b) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const len = Math.hypot(dx, dy, dz);
    mesh.visible = len > 0.4;
    if (!mesh.visible) return;
    mesh.scale.set(1, len, 1);
    mesh.position.set(a[0] + dx / 2, a[1] + dy / 2, a[2] + dz / 2);
    mesh.quaternion.setFromUnitVectors(Y_AXIS, new THREE.Vector3(dx / len, dy / len, dz / len));
  }

  function setLine(line, a, b) {
    const pos = line.geometry.attributes.position;
    pos.setXYZ(0, a[0], a[1], a[2]);
    pos.setXYZ(1, b[0], b[1], b[2]);
    pos.needsUpdate = true;
    line.geometry.computeBoundingSphere();
  }

  function placePoint(mesh, p) {
    mesh.position.set(p[0], p[1], p[2]);
  }

  const readouts = {};
  let errorNode = null;
  let statusNode = null;
  let ikStatus = null;
  let solveBtn = null;
  let playToken = 0;
  const sliderInputs = [];
  const numberInputs = [];
  const baseSliders = [];
  const baseNumbers = [];
  const segmentInputs = {};
  let nzReadout = null;

  function fmtNum(value, digits) {
    const scale = 10 ** digits;
    return (Math.round(value * scale) / scale).toFixed(digits);
  }

  function segmentNumber(segment, key) {
    if (key === "x") return segment.mid[0];
    if (key === "y") return segment.mid[1];
    if (key === "z") return segment.mid[2];
    if (key === "nx") return segment.nxy[0];
    if (key === "ny") return segment.nxy[1];
    return segment.length;
  }

  function formatSegment(key, value) {
    return key === "nx" || key === "ny" ? fmtNum(value, 4) : fmtNum(value, 1);
  }

  function valuesInvalid(mid, nxy, length) {
    return mid.concat(nxy, [length]).some(function (value) {
      return !Number.isFinite(value);
    }) || length < 0;
  }

  function syncSegmentInputs() {
    ["x", "y", "z", "nx", "ny", "l"].forEach(function (key) {
      if (segmentInputs[key]) {
        segmentInputs[key].value = formatSegment(key, segmentNumber(state.segment, key));
      }
    });
  }

  function poseNow() {
    return K.worldPose(state.q, state.base);
  }

  function renderPose(pose) {
    chassis.position.set(pose.base[0], pose.base[1], 0);
    chassis.rotation.z = K.rad(pose.base[2]);
    const chain = pose.chain;
    for (let i = 0; i < armLinks.length; i++) placeLink(armLinks[i], chain[i], chain[i + 1]);
    placeLink(leftLink, pose.c, pose.pL);
    placeLink(rightLink, pose.c, pose.pR);
    chain.slice(0, 5).forEach(function (p, i) {
      placePoint(joints[i], p);
    });
    placePoint(leftTip, pose.pL);
    placePoint(rightTip, pose.pR);
    placePoint(centerTip, pose.pM);
    const ends = K.contactsFromSegment(state.segment);
    placePoint(targetLeft, ends.pL);
    placePoint(targetRight, ends.pR);
    setLine(targetLine, ends.pL, ends.pR);
    setLine(errorLeft, pose.pL, ends.pL);
    setLine(errorRight, pose.pR, ends.pR);
    const specs = ["q1", "q2", "q3", "q4", "q5"];
    specs.forEach(function (name, i) {
      const spec = pose.axes[name];
      axisLines[i].visible = state.showAxes;
      if (state.showAxes) setLine(axisLines[i], spec.origin, [
        spec.origin[0] + spec.axis[0] * 28,
        spec.origin[1] + spec.axis[1] * 28,
        spec.origin[2] + spec.axis[2] * 28,
      ]);
    });

    if (readouts.pL) {
      readouts.pL.textContent = fmtVec(pose.pL);
      readouts.pR.textContent = fmtVec(pose.pR);
      readouts.pM.textContent = fmtVec(pose.pM);
      const got = K.segmentFromContacts(pose.pL, pose.pR);
      const mid = [
        got.mid[0] - state.segment.mid[0],
        got.mid[1] - state.segment.mid[1],
        got.mid[2] - state.segment.mid[2],
      ];
      const cosine = Math.max(-1, Math.min(1,
        got.direction[0] * ends.direction[0] +
        got.direction[1] * ends.direction[1] +
        got.direction[2] * ends.direction[2]
      ));
      const angle = Math.acos(cosine) * 180 / Math.PI;
      errorNode.innerHTML =
        "中点 <b>" + fmt(Math.hypot(mid[0], mid[1], mid[2])) + "</b> mm · 方向 <b>" +
        fmt(angle) + "</b>° · 长度 <b>" + fmt(Math.abs(got.length - state.segment.length)) + "</b> mm";
      if (nzReadout) nzReadout.textContent = fmtNum(ends.direction[2], 4);
    }
    draw();
    return pose;
  }

  function publish(pose) {
    listeners.forEach(function (fn) {
      fn(pose, state.q.slice());
    });
  }

  function commit(qDeg, options) {
    const opts = options || {};
    const raw = opts.clamp === false ? Array.from(qDeg, Number) : K.clamp(qDeg);
    state.q = raw.slice();
    raw.forEach(function (value, i) {
      if (sliderInputs[i]) sliderInputs[i].value = String(value);
      if (numberInputs[i]) numberInputs[i].value = fmt(value);
    });
    const pose = poseNow();
    renderPose(pose);
    publish(pose);
    return pose;
  }

  function syncBaseInputs() {
    state.base.forEach(function (value, i) {
      if (baseSliders[i]) baseSliders[i].value = String(value);
      if (baseNumbers[i]) baseNumbers[i].value = fmt(value);
    });
  }

  function commitBase(base) {
    state.base = K.asBase(base);
    syncBaseInputs();
    const pose = poseNow();
    renderPose(pose);
    publish(pose);
    return pose;
  }

  function buildPanel() {
    panel.innerHTML = "";
    const title = document.createElement("h1");
    title.textContent = "底盘 + 机械臂";
    const sub = document.createElement("p");
    sub.className = "sub";
    sub.textContent = "底盘 x、y、航向。目标是从左触点指向右触点的线段。";
    panel.appendChild(title);
    panel.appendChild(sub);

    const hBase = document.createElement("h2");
    hBase.textContent = "底盘 x y / mm，θ / °";
    panel.appendChild(hBase);
    const baseRanges = [[-600, 600], [-600, 600], [-180, 180]];
    ["x", "y", "θ"].forEach(function (name, index) {
      const row = document.createElement("div");
      row.className = "row";
      const label = document.createElement("label");
      label.textContent = name;
      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = String(baseRanges[index][0]);
      slider.max = String(baseRanges[index][1]);
      slider.step = index === 2 ? "0.1" : "1";
      slider.value = "0";
      const number = document.createElement("input");
      number.type = "number";
      number.step = slider.step;
      number.value = "0.0";
      slider.addEventListener("input", function () {
        const base = state.base.slice();
        base[index] = Number(slider.value);
        commitBase(base);
      });
      number.addEventListener("change", function () {
        const base = state.base.slice();
        base[index] = Number(number.value);
        commitBase(base);
      });
      baseSliders[index] = slider;
      baseNumbers[index] = number;
      row.append(label, slider, number);
      panel.appendChild(row);
    });

    const hJoints = document.createElement("h2");
    hJoints.textContent = "关节角 / °";
    panel.appendChild(hJoints);
    K.JOINT_NAMES.forEach(function (name, index) {
      const row = document.createElement("div");
      row.className = "row";
      const label = document.createElement("label");
      label.textContent = name;
      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = String(K.LIMITS_DEG[index][0]);
      slider.max = String(K.LIMITS_DEG[index][1]);
      slider.step = "0.1";
      slider.value = "0";
      slider.title = K.LIMITS_DEG[index][0] + "° .. " + K.LIMITS_DEG[index][1] + "°";
      const number = document.createElement("input");
      number.type = "number";
      number.step = "0.1";
      number.value = "0.0";
      slider.addEventListener("input", function () {
        const q = state.q.slice();
        q[index] = Number(slider.value);
        commit(q);
      });
      number.addEventListener("change", function () {
        const q = state.q.slice();
        q[index] = Number(number.value);
        commit(q);
      });
      sliderInputs[index] = slider;
      numberInputs[index] = number;
      row.append(label, slider, number);
      panel.appendChild(row);
    });

    const actions = document.createElement("div");
    actions.className = "actions";
    const zeroBtn = document.createElement("button");
    zeroBtn.type = "button";
    zeroBtn.textContent = "回零位";
    zeroBtn.addEventListener("click", function () {
      state.base = [0, 0, 0];
      syncBaseInputs();
      commit([0, 0, 0, 0, 0, 0]);
    });
    const demoBtn = document.createElement("button");
    demoBtn.type = "button";
    demoBtn.textContent = "弯折示例";
    demoBtn.addEventListener("click", function () {
      state.base = [150, -80, 35];
      syncBaseInputs();
      commit([40, 60, -100, 70, 15, 20]);
    });
    const viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.textContent = "复位视角";
    viewBtn.addEventListener("click", function () {
      look.set(0, 40, 240);
      radius = 1280;
      theta = -0.55;
      phi = 1.12;
      updateCamera();
      draw();
    });
    actions.append(zeroBtn, demoBtn, viewBtn);
    panel.appendChild(actions);

    const hPose = document.createElement("h2");
    hPose.textContent = "末端 / mm";
    panel.appendChild(hPose);
    const box = document.createElement("div");
    box.className = "readout";
    [["pL 左触点", "pL"], ["pR 右触点", "pR"], ["pM 中心", "pM"]].forEach(function (item) {
      const span = document.createElement("span");
      span.textContent = item[0];
      const value = document.createElement("div");
      value.textContent = "—";
      readouts[item[1]] = value;
      box.append(span, value);
    });
    panel.appendChild(box);

    const hTarget = document.createElement("h2");
    hTarget.textContent = "目标线段";
    panel.appendChild(hTarget);
    [
      ["x", "1"],
      ["y", "1"],
      ["z", "1"],
      ["nx", "0.01"],
      ["ny", "0.01"],
      ["l", "0.1"],
    ].forEach(function (item) {
      const key = item[0];
      const row = document.createElement("div");
      row.className = "target";
      const label = document.createElement("label");
      label.textContent = key;
      const input = document.createElement("input");
      input.type = "number";
      input.step = item[1];
      input.value = formatSegment(key, segmentNumber(state.segment, key));
      input.addEventListener("change", function () {
        const keys = ["x", "y", "z", "nx", "ny", "l"];
        const values = keys.map(function (name) {
          return Number(segmentInputs[name].value);
        });
        if (values.some(function (value) { return !Number.isFinite(value); }) || values[5] < 0) {
          syncSegmentInputs();
          return;
        }
        arm.setSegment(values, state.segment.zSign);
      });
      segmentInputs[key] = input;
      row.append(label, input);
      panel.appendChild(row);
    });
    const nzRow = document.createElement("div");
    nzRow.className = "target";
    const nzLabel = document.createElement("label");
    nzLabel.textContent = "nz";
    nzReadout = document.createElement("div");
    nzReadout.textContent = "0.0000";
    nzRow.append(nzLabel, nzReadout);
    panel.appendChild(nzRow);
    const copyRow = document.createElement("div");
    copyRow.className = "actions";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.textContent = "取当前线段";
    copyBtn.addEventListener("click", function () {
      const pose = poseNow();
      arm.setSegment(K.segmentFromContacts(pose.pL, pose.pR));
    });
    copyRow.appendChild(copyBtn);
    panel.appendChild(copyRow);
    errorNode = document.createElement("div");
    errorNode.className = "error";
    panel.appendChild(errorNode);

    const axisRow = document.createElement("label");
    axisRow.style.display = "flex";
    axisRow.style.gap = "8px";
    axisRow.style.marginTop = "10px";
    axisRow.style.fontSize = "12px";
    const axisCheck = document.createElement("input");
    axisCheck.type = "checkbox";
    axisCheck.addEventListener("change", function () {
      state.showAxes = axisCheck.checked;
      renderPose(poseNow());
    });
    axisRow.append(axisCheck, document.createTextNode("显示关节轴"));
    panel.appendChild(axisRow);

    const hIk = document.createElement("h2");
    hIk.textContent = "逆运动学";
    panel.appendChild(hIk);
    const methodSelect = document.createElement("select");
    methodSelect.id = "ik-method";
    [
      ["nls", "最小二乘"],
      ["weighted", "加权雅可比"],
      ["zerospace", "零空间"],
      ["sqp", "SQP 静态最优"],
      ["qp", "QP 实时规划"],
      ["mpc", "MPC 连续运动"],
    ].forEach(function (item) {
      const option = document.createElement("option");
      option.value = item[0];
      option.textContent = item[1];
      methodSelect.appendChild(option);
    });
    panel.appendChild(methodSelect);
    const ikNote = document.createElement("div");
    ikNote.id = "ik-note";
    panel.appendChild(ikNote);
    methodSelect.addEventListener("change", function () {
      ikNote.textContent = ikNoteFor(methodSelect.value);
    });
    ikNote.textContent = ikNoteFor(methodSelect.value);
    const solveRow = document.createElement("div");
    solveRow.className = "actions";
    solveBtn = document.createElement("button");
    solveBtn.type = "button";
    solveBtn.className = "primary";
    solveBtn.textContent = "求解到目标";
    solveBtn.addEventListener("click", function () {
      solveIk().catch(function () { /* 失败原因已经写在状态栏 */ });
    });
    solveRow.appendChild(solveBtn);
    panel.appendChild(solveRow);
    ikStatus = document.createElement("div");
    ikStatus.id = "ik-status";
    ikStatus.textContent = "以当前姿态为初值，把左右触点送到这条线段上。";
    panel.appendChild(ikStatus);

    statusNode = document.createElement("div");
    statusNode.id = "status";
    panel.appendChild(statusNode);
  }

  const canvas = renderer.domElement;
  let drag = null;
  canvas.addEventListener("contextmenu", function (event) {
    event.preventDefault();
  });
  canvas.addEventListener("pointerdown", function (event) {
    canvas.setPointerCapture(event.pointerId);
    drag = { x: event.clientX, y: event.clientY, button: event.button };
  });
  canvas.addEventListener("pointerup", function () {
    drag = null;
  });
  canvas.addEventListener("pointermove", function (event) {
    if (!drag) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    const pan = drag.button === 2 || event.shiftKey;
    if (pan) {
      camera.updateMatrixWorld();
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      const scale = radius * 0.0012;
      look.addScaledVector(right, -dx * scale);
      look.addScaledVector(up, dy * scale);
    } else {
      theta -= dx * 0.0075;
      phi = Math.min(Math.PI - 0.08, Math.max(0.12, phi + dy * 0.0075));
    }
    updateCamera();
    draw();
  });
  canvas.addEventListener("wheel", function (event) {
    event.preventDefault();
    radius = Math.min(2400, Math.max(140, radius * Math.exp(event.deltaY * 0.001)));
    updateCamera();
    draw();
  }, { passive: false });

  function ikNoteFor(method) {
    if (method === "zerospace") return "跟踪这条线段的两端，并在冗余方向上提高触点精度。";
    if (method === "qp") return "每个周期把两端往线段上送一步，页面连续播放。";
    if (method === "mpc") return "沿预测轨迹把两端送到这条线段上。";
    if (method === "sqp") return "把两端和姿态代价解到静态最优，然后直接到位。";
    if (method === "weighted") return "每步优先少动精度差的自由度，把两端送到线段上。";
    return "带关节限位的最小二乘，把两端送到线段上。";
  }

  function applyState(values) {
    const next = Array.from(values, Number);
    state.base = K.asBase(next.slice(0, 3));
    syncBaseInputs();
    commit(next.slice(3));
  }

  function playTrajectory(token, rows) {
    let index = 0;
    function frame() {
      if (token !== playToken) return;
      applyState(rows[index]);
      index += 1;
      if (index < rows.length) window.setTimeout(frame, 80);
    }
    frame();
  }

  function solveIk() {
    const token = ++playToken;
    const method = document.getElementById("ik-method").value;
    solveBtn.disabled = true;
    ikStatus.classList.remove("bad");
    ikStatus.textContent = "求解中…";
    return fetch("/api/ik", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        method: method,
        segment: state.segment.mid.concat(state.segment.nxy, [state.segment.length]),
        z_sign: state.segment.zSign,
        state: state.base.concat(state.q),
      }),
    }).then(function (response) {
      return response.json().then(function (data) {
        if (!response.ok || !data.ok) throw new Error(data.message || "求解失败");
        return data;
      });
    }).then(function (data) {
      if (token !== playToken) return data;
      ikStatus.textContent = data.message;
      ikStatus.classList.toggle("bad", !data.success);
      if (data.trajectory && data.trajectory.length > 1) playTrajectory(token, data.trajectory);
      else applyState(data.state);
      return data;
    }).catch(function (err) {
      if (token !== playToken) return;
      const text = String(err.message || err);
      ikStatus.textContent = text === "Failed to fetch"
        ? "连不上求解服务。在项目目录运行 python viewer/ik_server.py 后再打开页面。"
        : text;
      ikStatus.classList.add("bad");
      throw err;
    }).finally(function () {
      if (solveBtn) solveBtn.disabled = false;
    });
  }

  const arm = {
    limits: K.LIMITS_DEG,
    names: K.JOINT_NAMES,
    rad: K.rad,
    deg: K.deg,
    transforms: K.transforms,
    detail: K.detail,
    jacobian: function (qDeg, target) {
      return K.jacobianWorld(qDeg || state.q, state.base, target || "pM");
    },
    forward: function (qDeg) {
      return K.worldPose(qDeg || state.q, state.base);
    },
    getChassis: function () {
      return state.base.slice();
    },
    setChassis: function (base) {
      return commitBase(base);
    },
    getJoints: function () {
      return state.q.slice();
    },
    setJoints: function (qDeg, options) {
      return commit(qDeg, options);
    },
    applyDelta: function (dqDeg, options) {
      const q = state.q.map(function (value, i) {
        return value + Number(dqDeg[i] || 0);
      });
      return commit(q, options);
    },
    getSegment: function () {
      const ends = K.contactsFromSegment(state.segment);
      return {
        coords: state.segment.mid.concat(state.segment.nxy, [state.segment.length]),
        zSign: state.segment.zSign,
        direction: ends.direction.slice(),
        pL: ends.pL,
        pR: ends.pR,
      };
    },
    setSegment: function (coords, zSign) {
      let mid;
      let nxy;
      let length;
      let sign;
      if (coords && coords.mid) {
        mid = coords.mid.slice();
        nxy = coords.nxy.slice();
        length = Number(coords.length);
        sign = coords.zSign;
      } else {
        const values = Array.from(coords, Number);
        if (values.length !== 6) throw new Error("线段必须是 [x, y, z, nx, ny, l]");
        mid = values.slice(0, 3);
        nxy = values.slice(3, 5);
        length = values[5];
        sign = zSign;
      }
      if (valuesInvalid(mid, nxy, length)) throw new Error("线段坐标必须是有限数，长度不能为负");
      const ends = K.contactsFromSegment({
        mid: mid,
        nxy: nxy,
        length: length,
        zSign: sign < 0 ? -1 : 1,
      });
      state.segment = {
        mid: mid.slice(),
        nxy: [ends.direction[0], ends.direction[1]],
        length: length,
        zSign: ends.zSign,
      };
      syncSegmentInputs();
      return renderPose(poseNow());
    },
    getTaskError: function () {
      const pose = poseNow();
      const got = K.segmentFromContacts(pose.pL, pose.pR);
      const ends = K.contactsFromSegment(state.segment);
      const mid = [
        got.mid[0] - state.segment.mid[0],
        got.mid[1] - state.segment.mid[1],
        got.mid[2] - state.segment.mid[2],
      ];
      return {
        segment: arm.getSegment(),
        midpointError: Math.hypot(mid[0], mid[1], mid[2]),
        pL: ends.pL,
        pR: ends.pR,
      };
    },
    onChange: function (fn) {
      listeners.add(fn);
      return function () {
        listeners.delete(fn);
      };
    },
    solve: function () {
      return solveIk();
    },
  };

  buildPanel();
  const check = K.selfCheck();
  const z0 = check.zeroLeft.map(function (v) {
    return (Math.round(v * 10) / 10).toFixed(1);
  }).join(", ");
  statusNode.textContent = check.ok
    ? "世界系零位左触点 (" + z0 + ")"
    : "运动学自检未通过";
  statusNode.classList.toggle("bad", !check.ok);
  updateCamera();
  resize();
  window.addEventListener("resize", resize);
  commit(state.q);
  window.arm = arm;
  window.dispatchEvent(new CustomEvent("arm-ready", { detail: arm }));
})();
