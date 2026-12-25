"""Offline MuJoCo toy quadrotor. SI units. Body +y is forward, world +z up.

Four instantaneous thrusts with reaction torques, a free rigid body, a
spherical contact envelope and a perfect state-feedback controller. No radio,
real firmware, camera processing, propeller dynamics, aerodynamics or noise.
"""
from functools import lru_cache
import math
from pathlib import Path
import sys

_vendor = Path(__file__).resolve().parent / "vendor"
if _vendor.is_dir() and str(_vendor) not in sys.path:
    sys.path.append(str(_vendor))
import mujoco as mj


@lru_cache(maxsize=32)
def _model(door_spans):
    boxes = []
    def wall(name, x1, x2, y1, y2, z1=0., z2=3.):
        if x2 <= x1 or y2 <= y1 or z2 <= z1:
            return
        boxes.append(f'<geom name="{name}" type="box" pos="{(x1+x2)/2} {(y1+y2)/2} {(z1+z2)/2}" '
                     f'size="{(x2-x1)/2} {(y2-y1)/2} {(z2-z1)/2}"/>')

    wall("floor", -4, 4, -7, 3, -.08, 0.)
    wall("ceiling", -4, 4, -7, 3, 3., 3.08)
    wall("west", -4.08, -4., -7, 3)
    wall("east", 4., 4.08, -7, 3)
    wall("south", -4., 4., -7.08, -7.)
    wall("north", -4., 4., 3., 3.08)
    wall("divider", -.04, .04, 0., 3.)
    wall("lintel", -4., 4., -.04, .04, 2.45, 3.)
    edge = -4.
    for i, (a, b) in enumerate(door_spans):
        if not edge <= a < b <= 4:
            raise ValueError("Invalid or overlapping openings")
        wall(f"portal{i}", edge, a, -.04, .04, 0., 2.45)
        edge = b
    wall("portal2", edge, 4., -.04, .04, 0., 2.45)
    sites, motors = [], []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        sites.append(f'<site name="r{i}" pos="{sx*.08} {sy*.08} 0" size=".005"/>')
        motors.append(f'<general site="r{i}" gear="0 0 1 0 0 {sx*sy*.012}" '
                      'ctrllimited="true" ctrlrange="0 2.5"/>')
    return mj.MjModel.from_xml_string(f"""
    <mujoco model="indoor_sim_only">
      <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
      <worldbody>
        {''.join(boxes)}
        <body name="quad" pos="0 -5.5 1.4">
          <freejoint/>
          <inertial mass=".25" pos="0 0 0" diaginertia=".0018 .0018 .003"/>
          <geom type="sphere" size=".14"/>
          {''.join(sites)}
        </body>
      </worldbody>
      <actuator>{''.join(motors)}</actuator>
    </mujoco>""")


class Quad:
    """Simulation state. Each step consumes 100 ms. Collision flag is latched."""
    def __init__(self, x, y, doors):
        spans = tuple(sorted((float(d["x"])-float(d["w"])/2,
                              float(d["x"])+float(d["w"])/2) for d in doors))
        if len(spans) != 2:
            raise ValueError("Two door openings required")
        self.m = _model(spans)
        self.d = mj.MjData(self.m)
        self.d.qpos[:3] = x, y, 1.4
        mj.mj_forward(self.m, self.d)
        self.collision = self.d.ncon > 0

    x = property(lambda self: float(self.d.qpos[0]))
    y = property(lambda self: float(self.d.qpos[1]))
    z = property(lambda self: float(self.d.qpos[2]))
    vx = property(lambda self: float(self.d.qvel[0]))
    vy = property(lambda self: float(self.d.qvel[1]))

    def step(self, vx, vy):
        if not (math.isfinite(vx) and math.isfinite(vy)):
            raise ValueError("Expected finite velocity commands")
        vx = min(1.8, max(-1.8, float(vx)))
        vy = min(1.3, max(-1.3, float(vy)))
        m, d = self.m, self.d
        v, p, u = d.qvel, d.qpos, d.ctrl
        for _ in range(20):
            # Ideal velocity and altitude feedback in world coordinates.
            ax = max(-4., min(4., 5.*(vx-v[0])))
            ay = max(-4., min(4., 5.*(vy-v[1])))
            az = max(3., min(16., 9.81 + 45.*(1.4-p[2])-12.*v[2]))
            # Rotation from current quaternion, updated every 5 ms.
            w, i, j, k = p[3], p[4], p[5], p[6]
            r00, r10, r20 = 1-2*(j*j+k*k), 2*(i*j+k*w), 2*(i*k-j*w)
            r01, r11, r21 = 2*(i*j-k*w), 1-2*(i*i+k*k), 2*(j*k+i*w)
            r22 = 1-2*(i*i+j*j)
            length = math.sqrt(ax*ax+ay*ay+az*az)
            # Body-frame error of the thrust axis, plus a yaw stabilizer.
            ex = -(r01*ax+r11*ay+r21*az)/length
            ey = (r00*ax+r10*ay+r20*az)/length
            yaw = math.atan2(r10, r00)
            tx = .0018*(500.*ex-35.*v[3])
            ty = .0018*(500.*ey-35.*v[4])
            tz = .003*(-120.*yaw-20.*v[5])
            # Rotor mixer. MuJoCo clamps each motor and integrates 6-DoF.
            a = .25*az/max(.4,r22)/4.
            b, c, e = tx/.32, ty/.32, tz/.048
            scale = min(1., .97*min(a,2.5-a)/(abs(b)+abs(c)+abs(e)+1e-12))
            b, c, e = b*scale, c*scale, e*scale
            u[0], u[1], u[2], u[3] = a+b-c+e, a+b+c-e, a-b+c+e, a-b-c-e
            mj.mj_step(m, d)
            if d.ncon:
                self.collision = True
        # mj_step checks contacts at the start of the integration interval.
        mj.mj_forward(m, d)
        self.collision |= d.ncon > 0
