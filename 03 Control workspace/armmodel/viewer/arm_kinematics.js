/* 与 model.py 相同的正运动学和位置雅可比。
 * 角度为度，长度为毫米，雅可比单位为 mm/rad。
 * 连杆长度和限位要与 model.py 保持一致。
 *
 * 纯计算：ArmKinematics.forward(q)、ArmKinematics.jacobian(q, "pM")
 * 带三维视图时用 window.arm.setJoints(q)，见 arm_viewer.js。
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (root) root.ArmKinematics = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const D1 = 54.048012164686;
  const A2 = 134.416446394797;
  const A3 = 134.444631186569;
  const A4 = 54.4833339503674;
  const FINGER_Z0 = 62.4968;
  const FINGER_R = 30.0;
  const ARM_LIMIT = (2.09 * 180) / Math.PI;
  const GRIP_LIMIT = (1.57 * 180) / Math.PI;

  const LIMITS_DEG = [
    [-ARM_LIMIT, ARM_LIMIT],
    [-ARM_LIMIT, ARM_LIMIT],
    [-ARM_LIMIT, ARM_LIMIT],
    [-ARM_LIMIT, ARM_LIMIT],
    [-ARM_LIMIT, ARM_LIMIT],
    [-5, GRIP_LIMIT],
  ];

  const JOINT_NAMES = ["q1", "q2", "q3", "q4", "q5", "q6"];
  const BASE_NAMES = ["x", "y", "yaw"];
  const TASK_POINTS = ["pL", "pR", "pM", "o5"];

  const Q1_POSITION = [0, 0, 48.5];
  const ARM_HOLES = [
    [-60, 47.5, 5],
    [60, 47.5, 5],
    [-60, -217.5, 5],
    [60, -217.5, 5],
  ];
  const BASE_HOLES = [
    [-60, 132.5, 0],
    [60, 132.5, 0],
    [-60, -132.5, 0],
    [60, -132.5, 0],
  ];
  const WHEEL_DIAMETER = 96;
  const WHEEL_ROLL_RADIUS = WHEEL_DIAMETER / 2;
  const WHEEL_AXIS_Z = -37;
  const WHEEL_WIDTH = 45;
  const ROLLER_NUM = 9;
  const WHEEL_CONTACTS = [
    [-107.5, 110.5, 0],
    [107.5, 110.5, 0],
    [-107.5, -87.5, 0],
    [107.5, -87.5, 0],
  ];
  // 与 model.py 的 ROLLER_SIGN 一致。俯视轮顶呈 X：左前、右后为 \，右前、左后为 /。
  const ROLLER_SIGN = [-1, 1, 1, -1];

  function asQ(qDeg) {
    if (!qDeg || qDeg.length !== 6) throw new Error("关节角必须是长度为 6 的数组，单位度");
    return Array.from(qDeg, Number);
  }

  function rad(deg) {
    return (deg * Math.PI) / 180;
  }

  function deg(radians) {
    return (radians * 180) / Math.PI;
  }

  function add(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }

  function sub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function scale(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }

  function cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function mul3(R, v) {
    return [
      R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
      R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
      R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    ];
  }

  function mul33(A, B) {
    const C = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
      }
    }
    return C;
  }

  function rotZ(angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [
      [c, -s, 0],
      [s, c, 0],
      [0, 0, 1],
    ];
  }

  function rotX(angle) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    return [
      [1, 0, 0],
      [0, c, -s],
      [0, s, c],
    ];
  }

  function col(R, index) {
    return [R[0][index], R[1][index], R[2][index]];
  }

  // 四个孔一一对应，只差同一个平移。
  const ARM_BASE_IN_CHASSIS = sub(BASE_HOLES[0], ARM_HOLES[0]);
  ARM_HOLES.forEach(function (hole, index) {
    const shift = sub(BASE_HOLES[index], hole);
    shift.forEach(function (value, axis) {
      if (Math.abs(value - ARM_BASE_IN_CHASSIS[axis]) > 1e-6) {
        throw new Error("螺丝孔不能用同一个平移对齐");
      }
    });
  });
  const Q1_IN_CHASSIS = add(ARM_BASE_IN_CHASSIS, Q1_POSITION);

  function asBase(base) {
    if (!base) return [0, 0, 0];
    if (base.length !== 3) throw new Error("底盘位姿必须是 [x, y, yaw]，x/y 为 mm，yaw 为度");
    return Array.from(base, Number);
  }

  function ident4() {
    return [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ];
  }

  function mul4(A, B) {
    const C = [0, 1, 2, 3].map(function () {
      return [0, 0, 0, 0];
    });
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        C[i][j] =
          A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] + A[i][3] * B[3][j];
      }
    }
    return C;
  }

  function mul4Point(T, p) {
    return [
      T[0][0] * p[0] + T[0][1] * p[1] + T[0][2] * p[2] + T[0][3] * p[3],
      T[1][0] * p[0] + T[1][1] * p[1] + T[1][2] * p[2] + T[1][3] * p[3],
      T[2][0] * p[0] + T[2][1] * p[1] + T[2][2] * p[2] + T[2][3] * p[3],
    ];
  }

  function transforms(qDeg) {
    const q = asQ(qDeg);
    const q1 = rad(q[0]);
    const q2 = rad(q[1]);
    const q3 = rad(q[2]);
    const q4 = rad(q[3]);
    const q5 = rad(q[4]);
    const q6 = rad(q[5]);
    const c1 = Math.cos(q1);
    const s1 = Math.sin(q1);
    const c2 = Math.cos(q2);
    const s2 = Math.sin(q2);
    const c3 = Math.cos(q3);
    const s3 = Math.sin(q3);
    const c4 = Math.cos(q4);
    const s4 = Math.sin(q4);
    const c5 = Math.cos(q5);
    const s5 = Math.sin(q5);
    const c6 = Math.cos(q6);
    const s6 = Math.sin(q6);
    return {
      T01: [
        [c1, -s1, 0, 0],
        [s1, c1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
      ],
      T12: [
        [1, 0, 0, 0],
        [0, c2, -s2, 0],
        [0, s2, c2, D1],
        [0, 0, 0, 1],
      ],
      T23: [
        [1, 0, 0, 0],
        [0, c3, -s3, 0],
        [0, s3, c3, A2],
        [0, 0, 0, 1],
      ],
      T34: [
        [1, 0, 0, 0],
        [0, c4, -s4, 0],
        [0, s4, c4, A3],
        [0, 0, 0, 1],
      ],
      T45: [
        [c5, -s5, 0, 0],
        [s5, c5, 0, 0],
        [0, 0, 1, A4],
        [0, 0, 0, 1],
      ],
      p5L: [0, -FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1],
      p5R: [0, FINGER_R * c6, FINGER_Z0 + FINGER_R * s6, 1],
    };
  }

  function detail(qDeg) {
    const q = asQ(qDeg);
    const q1 = rad(q[0]);
    const q2 = rad(q[1]);
    const q3 = rad(q[2]);
    const q4 = rad(q[3]);
    const q5 = rad(q[4]);
    const q6 = rad(q[5]);
    const R1 = rotZ(q1);
    const o0 = [0, 0, 0];
    const o2 = mul3(R1, [0, 0, D1]);
    const R2 = mul33(R1, rotX(q2));
    const o3 = add(o2, mul3(R2, [0, 0, A2]));
    const R3 = mul33(R2, rotX(q3));
    const o4 = add(o3, mul3(R3, [0, 0, A3]));
    const R4 = mul33(R3, rotX(q4));
    const o5 = add(o4, mul3(R4, [0, 0, A4]));
    const R5 = mul33(R4, rotZ(q5));
    const localZ = FINGER_Z0 + FINGER_R * Math.sin(q6);
    const localY = FINGER_R * Math.cos(q6);
    const c = add(o5, mul3(R5, [0, 0, FINGER_Z0]));
    const pL = add(o5, mul3(R5, [0, -localY, localZ]));
    const pR = add(o5, mul3(R5, [0, localY, localZ]));
    const pM = add(o5, mul3(R5, [0, 0, localZ]));
    return {
      q: q,
      o0: o0,
      o2: o2,
      o3: o3,
      o4: o4,
      o5: o5,
      c: c,
      pL: pL,
      pR: pR,
      pM: pM,
      R5: R5,
      x5: col(R5, 0),
      z5: col(R5, 2),
      axes: {
        q1: { axis: [0, 0, 1], origin: o0 },
        q2: { axis: [R1[0][0], R1[1][0], R1[2][0]], origin: o2 },
        q3: { axis: [R2[0][0], R2[1][0], R2[2][0]], origin: o3 },
        q4: { axis: [R3[0][0], R3[1][0], R3[2][0]], origin: o4 },
        q5: { axis: col(R4, 2), origin: o5 },
      },
      chain: [o0, o2, o3, o4, o5, c],
    };
  }

  function forward(qDeg) {
    const pack = transforms(qDeg);
    let T = ident4();
    const origins = [[0, 0, 0]];
    ["T01", "T12", "T23", "T34", "T45"].forEach(function (key) {
      T = mul4(T, pack[key]);
      origins.push([T[0][3], T[1][3], T[2][3]]);
    });
    const pL = mul4Point(T, pack.p5L);
    const pR = mul4Point(T, pack.p5R);
    const c = mul4Point(T, [0, 0, FINGER_Z0, 1]);
    const pM = scale(add(pL, pR), 0.5);
    const R5 = [0, 1, 2].map(function (row) {
      return [T[row][0], T[row][1], T[row][2]];
    });
    return {
      q: asQ(qDeg),
      T05: T,
      origins: origins,
      o5: origins[5],
      c: c,
      pL: pL,
      pR: pR,
      pM: pM,
      R5: R5,
      chain: [origins[0], origins[2], origins[3], origins[4], origins[5], c],
    };
  }

  function jacobian(qDeg, target) {
    const name = target || "pL";
    if (TASK_POINTS.indexOf(name) < 0) throw new Error("未知目标点 " + name);
    const model = detail(qDeg);
    const point = model[name];
    const jac = [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
    ];
    ["q1", "q2", "q3", "q4", "q5"].forEach(function (joint, column) {
      const spec = model.axes[joint];
      const vel = cross(spec.axis, sub(point, spec.origin));
      jac[0][column] = vel[0];
      jac[1][column] = vel[1];
      jac[2][column] = vel[2];
    });
    let vel6 = [0, 0, 0];
    if (name === "pL") vel6 = cross(scale(model.x5, -1), sub(point, model.c));
    else if (name === "pR") vel6 = cross(model.x5, sub(point, model.c));
    else if (name === "pM") vel6 = scale(model.z5, FINGER_R * Math.cos(rad(model.q[5])));
    jac[0][5] = vel6[0];
    jac[1][5] = vel6[1];
    jac[2][5] = vel6[2];
    return jac;
  }

  function worldPose(qDeg, base) {
    const b = asBase(base);
    const local = detail(qDeg);
    const R = rotZ(rad(b[2]));
    function pt(p) {
      const rotated = mul3(R, add(p, Q1_IN_CHASSIS));
      return [rotated[0] + b[0], rotated[1] + b[1], rotated[2]];
    }
    function vc(v) {
      return mul3(R, v);
    }
    const axes = {};
    ["q1", "q2", "q3", "q4", "q5"].forEach(function (name) {
      axes[name] = { axis: vc(local.axes[name].axis), origin: pt(local.axes[name].origin) };
    });
    return {
      q: local.q,
      base: b,
      o5: pt(local.o5),
      c: pt(local.c),
      pL: pt(local.pL),
      pR: pt(local.pR),
      pM: pt(local.pM),
      x5: vc(local.x5),
      z5: vc(local.z5),
      axes: axes,
      chain: local.chain.map(pt),
    };
  }

  function jacobianWorld(qDeg, base, target) {
    const b = asBase(base);
    const name = target || "pL";
    if (TASK_POINTS.indexOf(name) < 0) throw new Error("未知目标点 " + name);
    const R = rotZ(rad(b[2]));
    const localJ = jacobian(qDeg, name);
    const point = worldPose(qDeg, b)[name];
    const lever = [point[0] - b[0], point[1] - b[1], point[2]];
    const yawCol = cross([0, 0, 1], lever);
    const jac = [0, 1, 2].map(function () {
      return [0, 0, 0, 0, 0, 0, 0, 0, 0];
    });
    jac[0][0] = 1;
    jac[1][1] = 1;
    jac[0][2] = yawCol[0];
    jac[1][2] = yawCol[1];
    jac[2][2] = yawCol[2];
    for (let c = 0; c < 6; c++) {
      const worldCol = mul3(R, [localJ[0][c], localJ[1][c], localJ[2][c]]);
      jac[0][c + 3] = worldCol[0];
      jac[1][c + 3] = worldCol[1];
      jac[2][c + 3] = worldCol[2];
    }
    return jac;
  }

  // 左右触点连成的有向线段，与 model.contact_segment 相同。
  // 6 个数是中点 xyz、n_x、n_y、长度。n_z = σ sqrt(1 - n_x² - n_y²)，σ 单独保存。
  function segmentFromContacts(pL, pR) {
    const delta = [pR[0] - pL[0], pR[1] - pL[1], pR[2] - pL[2]];
    const length = Math.hypot(delta[0], delta[1], delta[2]);
    if (length < 1e-9) throw new Error("左右触点重合，线段方向没有定义");
    const direction = [delta[0] / length, delta[1] / length, delta[2] / length];
    return {
      mid: [(pL[0] + pR[0]) / 2, (pL[1] + pR[1]) / 2, (pL[2] + pR[2]) / 2],
      nxy: [direction[0], direction[1]],
      length: length,
      zSign: direction[2] < 0 ? -1 : 1,
      direction: direction,
    };
  }

  function contactsFromSegment(segment) {
    let nx = segment.nxy[0];
    let ny = segment.nxy[1];
    let horizontal = nx * nx + ny * ny;
    let nz;
    if (horizontal > 1) {
      const scale = Math.sqrt(horizontal);
      nx /= scale;
      ny /= scale;
      nz = 0;
    } else {
      nz = (segment.zSign < 0 ? -1 : 1) * Math.sqrt(Math.max(0, 1 - horizontal));
    }
    const direction = [nx, ny, nz];
    const half = segment.length / 2;
    const pL = [segment.mid[0] - direction[0] * half, segment.mid[1] - direction[1] * half, segment.mid[2] - direction[2] * half];
    const pR = [segment.mid[0] + direction[0] * half, segment.mid[1] + direction[1] * half, segment.mid[2] + direction[2] * half];
    return { pL: pL, pR: pR, direction: direction, zSign: nz < 0 ? -1 : 1 };
  }

  function clamp(qDeg) {
    return asQ(qDeg).map(function (value, index) {
      return Math.min(LIMITS_DEG[index][1], Math.max(LIMITS_DEG[index][0], value));
    });
  }

  function selfCheck() {
    const zero = forward([0, 0, 0, 0, 0, 0]);
    const zeroOk =
      Math.abs(zero.pL[0]) < 1e-6 &&
      Math.abs(zero.pL[1] + FINGER_R) < 1e-6 &&
      Math.abs(zero.pL[2] - (D1 + A2 + A3 + A4 + FINGER_Z0)) < 1e-6 &&
      Math.abs(zero.pR[1] - FINGER_R) < 1e-6 &&
      Math.abs(zero.pM[2] - (D1 + A2 + A3 + A4 + FINGER_Z0)) < 1e-6;
    const samples = [
      [20, -30, 45, -20, 15, 25],
      [0, 40, 0, 0, 0, 0],
      [40, 60, -100, 70, 15, 20],
    ];
    let maxGap = 0;
    samples.forEach(function (q) {
      const byMatrix = forward(q);
      const byChain = detail(q);
      ["pL", "pR", "pM", "o5", "c"].forEach(function (key) {
        for (let i = 0; i < 3; i++) maxGap = Math.max(maxGap, Math.abs(byMatrix[key][i] - byChain[key][i]));
      });
    });
    const home = worldPose([0, 0, 0, 0, 0, 0], [0, 0, 0]);
    const mountOk =
      Math.abs(home.pL[0] - (zero.pL[0] + Q1_IN_CHASSIS[0])) < 1e-6 &&
      Math.abs(home.pL[1] - (zero.pL[1] + Q1_IN_CHASSIS[1])) < 1e-6 &&
      Math.abs(home.pL[2] - (zero.pL[2] + Q1_IN_CHASSIS[2])) < 1e-6;
    const q = [20, -30, 45, -20, 15, 25];
    const base = [120, -40, 90];
    const jac = jacobianWorld(q, base, "pM");
    let worldGap = 0;
    function atBase(next) {
      return worldPose(q, next).pM;
    }
    [0, 1].forEach(function (index) {
      const step = 1e-3;
      const hi = base.slice();
      const lo = base.slice();
      hi[index] += step;
      lo[index] -= step;
      const num = scale(sub(atBase(hi), atBase(lo)), 1 / (2 * step));
      for (let row = 0; row < 3; row++) worldGap = Math.max(worldGap, Math.abs(num[row] - jac[row][index]));
    });
    const yawStep = 1e-4;
    const hi = base.slice();
    const lo = base.slice();
    hi[2] += yawStep;
    lo[2] -= yawStep;
    const numYaw = scale(sub(atBase(hi), atBase(lo)), 1 / (2 * rad(yawStep)));
    for (let row = 0; row < 3; row++) worldGap = Math.max(worldGap, Math.abs(numYaw[row] - jac[row][2]));
    const homeSegment = segmentFromContacts(home.pL, home.pR);
    const homeEnds = contactsFromSegment(homeSegment);
    const segmentGap = Math.max(
      Math.hypot(homeEnds.pL[0] - home.pL[0], homeEnds.pL[1] - home.pL[1], homeEnds.pL[2] - home.pL[2]),
      Math.hypot(homeEnds.pR[0] - home.pR[0], homeEnds.pR[1] - home.pR[1], homeEnds.pR[2] - home.pR[2])
    );
    return {
      ok: zeroOk && mountOk && maxGap < 1e-6 && worldGap < 1e-4 && segmentGap < 1e-6,
      zeroLeft: home.pL,
      matrixGapMm: maxGap,
      worldGap: worldGap,
    };
  }

  return {
    D1: D1,
    A2: A2,
    A3: A3,
    A4: A4,
    FINGER_Z0: FINGER_Z0,
    FINGER_R: FINGER_R,
    LIMITS_DEG: LIMITS_DEG,
    JOINT_NAMES: JOINT_NAMES,
    BASE_NAMES: BASE_NAMES,
    TASK_POINTS: TASK_POINTS,
    Q1_IN_CHASSIS: Q1_IN_CHASSIS,
    BASE_HOLES: BASE_HOLES,
    WHEEL_CONTACTS: WHEEL_CONTACTS,
    WHEEL_ROLL_RADIUS: WHEEL_ROLL_RADIUS,
    WHEEL_AXIS_Z: WHEEL_AXIS_Z,
    WHEEL_WIDTH: WHEEL_WIDTH,
    ROLLER_NUM: ROLLER_NUM,
    ROLLER_SIGN: ROLLER_SIGN,
    rad: rad,
    deg: deg,
    asBase: asBase,
    transforms: transforms,
    detail: detail,
    forward: forward,
    worldPose: worldPose,
    jacobian: jacobian,
    jacobianWorld: jacobianWorld,
    clamp: clamp,
    segmentFromContacts: segmentFromContacts,
    contactsFromSegment: contactsFromSegment,
    selfCheck: selfCheck,
  };
});
