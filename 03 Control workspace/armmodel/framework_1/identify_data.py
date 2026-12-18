"""Controlled same-geometry density variations and observable inertia audit."""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from framework_1.oracle import ROOT


def symmetric_basis():
    basis = np.zeros((6,3,3))
    basis[0,0,0] = basis[1,1,1] = basis[2,2,2] = 1
    basis[3,0,1] = basis[3,1,0] = 1
    basis[4,0,2] = basis[4,2,0] = 1
    basis[5,1,2] = basis[5,2,1] = 1
    return basis


def simulate(mesh, density, seed):
    xml = f"""<mujoco><option timestep=".0005" gravity="0 0 0"/>
    <asset><mesh name="shape" file="object.obj"/></asset>
    <worldbody><body name="target"><freejoint/>
    <geom type="mesh" mesh="shape" density="{density}" contype="0" conaffinity="0"/>
    </body></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml, assets={"object.obj":mesh.read_bytes()})
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    body = model.body("target").id
    mass = float(model.body_mass[body])
    qi = model.body_iquat[body].copy()
    from scipy.spatial.transform import Rotation
    axes = Rotation.from_quat(qi,scalar_first=True).as_matrix()
    inertia = (axes*model.body_inertia[body])@axes.T
    data.qpos[3:7] = Rotation.random(random_state=rng).as_quat(scalar_first=True)
    mujoco.mj_forward(model,data)
    rotations, velocities, impulses, angular = [], [], [], []
    def observe():
        mujoco.mj_forward(model,data)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,body,velocity,0)
        rotations.append(data.xmat[body].reshape(3,3).copy())
        velocities.append(np.r_[velocity[3:],velocity[:3]])
    observe()
    # Same seed gives identical applied wrenches for every density of a shape.
    reference_mass = mass*500/density
    length = max(float(np.linalg.norm(np.sqrt(np.maximum(np.linalg.eigvalsh(inertia)/mass,0)))),.005)
    for frame in range(25):
        force = reference_mass*rng.normal(size=3)*8
        torque = reference_mass*length*rng.normal(size=3)*3
        data.xfrc_applied[body,:3] = force
        data.xfrc_applied[body,3:] = torque
        for _ in range(10):
            mujoco.mj_step(model,data)
        impulses.append(force*.005)
        angular.append(torque*.005)
        observe()
    return np.array(rotations),np.array(velocities),np.array(impulses),np.array(angular),mass,inertia


def estimate(rotations, velocities, impulses, angular):
    # Only the first 20 intervals are visible to the estimator.
    r, v = rotations[:21], velocities[:21]
    dv = np.diff(v[:,:3],axis=0)
    mass = float(np.sum(dv*impulses[:20])/max(np.sum(dv*dv),1e-20))
    basis = symmetric_basis()
    world_basis = np.einsum("nij,kjl,nml->nkim",r,basis,r)
    momentum_basis = np.einsum("nkij,nj->nki",world_basis,v[:,3:])
    design = np.diff(momentum_basis,axis=0).transpose(0,2,1).reshape(-1,6)
    coefficients,_,rank,_ = np.linalg.lstsq(design,angular[:20].reshape(-1),rcond=None)
    inertia = np.einsum("k,kij->ij",coefficients,basis)
    return mass,inertia,int(rank),float(np.linalg.cond(design))


def main():
    folder = ROOT/"framework_1/identification_data"
    folder.mkdir(exist_ok=True)
    with (ROOT/"datasets/catalog/episodes.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assets = {}
    for row in rows:
        assets.setdefault(row["asset_id"],row)
    report = {}
    for split in ("train","validation","test"):
        selected = [row for row in assets.values() if row["split"]==split]
        records = []
        stats = []
        for asset_index,row in enumerate(selected):
            for trial in range(4):
                seed = 1000+asset_index*4+trial
                for density in (250,500,1000):
                    result = simulate(ROOT/row["model_obj"],density,seed)
                    r,v,j,k,m,ib = result
                    mh,ih,rank,condition = estimate(r,v,j,k)
                    stats.append([abs(mh-m)/m,np.linalg.norm(ih-ib)/np.linalg.norm(ib),rank,condition])
                    records.append((row["asset_id"],density,r,v,j,k,m,ib))
        np.savez_compressed(folder/(split+".npz"),
                            asset=np.array([x[0] for x in records]),
                            density=np.array([x[1] for x in records]),
                            rotation=np.stack([x[2] for x in records]),
                            velocity=np.stack([x[3] for x in records]),
                            impulse=np.stack([x[4] for x in records]),
                            angular_impulse=np.stack([x[5] for x in records]),
                            mass=np.array([x[6] for x in records]),
                            inertia=np.stack([x[7] for x in records]))
        a = np.array(stats)
        report[split] = dict(examples=len(records),assets=len(selected),
                             mean_relative_mass_error=float(a[:,0].mean()),
                             mean_relative_inertia_error=float(a[:,1].mean()),
                             min_rank=int(a[:,2].min()),median_condition=float(np.median(a[:,3])))
        print(split,report[split],flush=True)
    (folder/"audit.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
