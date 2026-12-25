export function quatRotateInverse(q, v) {
  const [w, qx, qy, qz] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx - w * tx + (qy * tz - qz * ty),
    vy - w * ty + (qz * tx - qx * tz),
    vz - w * tz + (qx * ty - qy * tx),
  ];
}

export class Controller {
  constructor(session, meta) {
    this.session = session;
    this.meta = meta;
    this.layout = meta.obs_layout;
    this.home = Float64Array.from(meta.home_ctrl);
    this.kp = Float64Array.from(meta.kp);
    this.kd = Float64Array.from(meta.kd);
    this.dt = Number(meta.ctrl_dt);
    const [f0, f1] = meta.gait_freq_range ?? [1.25, 1.5];
    this.gaitFreq = 0.5 * (f0 + f1);
    this.history = Number(meta.history ?? 1);
    this.frameSize = Number(meta.frame_size ?? meta.obs_size);
    this.scanSize = Number(meta.scan_size ?? 0);
    this.scanX = meta.scan_x ?? null;
    this.scanY = meta.scan_y ?? null;
    this.baseHeightTarget = Number(meta.base_height_target ?? 0.74);
    this.propSize = this.frameSize * this.history;
    this.obsSize = this.propSize + this.scanSize;
    this.reset();
  }

  reset() {
    this.lastAction = new Float32Array(this.home.length);
    this.phase = [0, Math.PI];
    this.obs = null;
  }

  async step(gyro, gravity, command, jointPos, jointVel, heightScan = null) {
    const L = this.layout;
    const frame = new Float32Array(this.frameSize);
    frame.set(gyro, L.gyro[0]);
    frame.set(gravity, L.gravity[0]);
    frame.set(command, L.command[0]);
    for (let i = 0; i < this.home.length; i++) {
      frame[L.joint_pos[0] + i] = jointPos[i] - this.home[i];
      frame[L.joint_vel[0] + i] = jointVel[i];
      frame[L.last_act[0] + i] = this.lastAction[i];
    }
    const g = L.gait[0];
    frame[g] = Math.cos(this.phase[0]);
    frame[g + 1] = Math.cos(this.phase[1]);
    frame[g + 2] = Math.sin(this.phase[0]);
    frame[g + 3] = Math.sin(this.phase[1]);

    if (this.obs === null) {
      this.obs = new Float32Array(this.obsSize);
      for (let h = 0; h < this.history; h++) this.obs.set(frame, h * this.frameSize);
    } else if (this.history > 1) {
      this.obs.copyWithin(this.frameSize, 0, this.propSize - this.frameSize);
      this.obs.set(frame, 0);
    } else {
      this.obs.set(frame, 0);
    }
    if (this.scanSize > 0) {
      if (heightScan) {
        this.obs.set(heightScan, this.propSize);
      } else {
        this.obs.fill(0, this.propSize, this.obsSize);
      }
    }

    const tensor = new ort.Tensor("float32", this.obs, [1, this.obsSize]);
    const out = await this.session.run({ obs: tensor });
    const action = out[this.session.outputNames[0]].data;
    const targets = out[this.session.outputNames[1]].data;

    this.lastAction.set(action);
    const dphi = 2 * Math.PI * this.gaitFreq * this.dt;
    for (let i = 0; i < 2; i++) {
      this.phase[i] = (((this.phase[i] + dphi + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    }
    return targets;
  }
}
