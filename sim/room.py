"""Sionna RT indoor rooms with a movable human for WiFi-sensing simulation.

A room is built from boxes (Mitsuba `cube` meshes): walls, floor, ceiling, optional furniture,
and a person. Two person models are available:

  * ``box``  - one 0.45 x 0.28 x 1.70 m block (the simplest model)
  * ``body`` - head, torso, two arms, two legs (six blocks, ~same volume)

Body tissue at 2.4-5 GHz is modelled with relative permittivity 40 and conductivity 3 S/m,
between published skin and muscle values. Positions are in metres; the room spans
x in [0, L], y in [0, W], z in [0, H].
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

import mitsuba as mi
import sionna.rt as rt
from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene_from_string
from sionna.rt.rcs import RCSSolver, TR38901SensingTarget

BODY_EPS, BODY_SIGMA = 40.0, 3.0
# Skin is rough at centimetre wavelengths and the body is curved: a flat box reflects only
# specularly and goes "dark" from most headings. A diffuse-scattering share models that.
BODY_SCATTER = 0.6

import os as _os
import sionna.rt.scenes as _scenes
SPHERE_PLY = _os.path.join(_os.path.dirname(_scenes.__file__), "sphere.ply")   # unit sphere, 15.9k faces

# (name, centre offset from feet-centre at yaw=0 (dx, dy, dz), half-extents (hx, hy, hz))
# Models whose name starts with "ellip" use smooth ellipsoids (curved, single specular point per part)
PERSON_PARTS = {
    "ellip": [
        ("head", (0.0, 0.0, 1.60), (0.09, 0.10, 0.12)),
        ("torso", (0.0, 0.0, 1.17), (0.17, 0.12, 0.32)),
        ("arm_l", (0.0, 0.24, 1.10), (0.05, 0.05, 0.33)),
        ("arm_r", (0.0, -0.24, 1.10), (0.05, 0.05, 0.33)),
        ("leg_l", (0.0, 0.09, 0.44), (0.07, 0.07, 0.45)),
        ("leg_r", (0.0, -0.09, 0.44), (0.07, 0.07, 0.45)),
    ],
    "box": [("torso", (0.0, 0.0, 0.85), (0.225, 0.14, 0.85))],
    "body": [
        ("head", (0.0, 0.0, 1.58), (0.09, 0.10, 0.12)),
        ("torso", (0.0, 0.0, 1.17), (0.18, 0.11, 0.29)),
        ("arm_l", (0.0, 0.24, 1.10), (0.05, 0.05, 0.32)),
        ("arm_r", (0.0, -0.24, 1.10), (0.05, 0.05, 0.32)),
        ("leg_l", (0.0, 0.09, 0.44), (0.07, 0.07, 0.44)),
        ("leg_r", (0.0, -0.09, 0.44), (0.07, 0.07, 0.44)),
    ],
}


@dataclass
class Box:
    name: str
    centre: Tuple[float, float, float]
    half: Tuple[float, float, float]
    material: str                      # key into RoomSpec.materials


@dataclass
class RoomSpec:
    size: Tuple[float, float, float] = (5.0, 4.0, 2.8)
    wall_thickness: float = 0.15
    # material id -> (kind, params). kind "itu": params = itu type; kind "custom": (eps_r, sigma)
    materials: Dict[str, Tuple[str, object]] = field(default_factory=lambda: {
        "wall": ("itu", "concrete"), "floor": ("itu", "concrete"), "ceiling": ("itu", "plasterboard"),
        "wood": ("itu", "wood"), "metal": ("itu", "metal"), "glass": ("itu", "glass"),
    })
    furniture: List[Box] = field(default_factory=lambda: [
        Box("table", (3.6, 1.0, 0.375), (0.6, 0.4, 0.375), "wood"),
        Box("cabinet", (0.3, 3.5, 0.9), (0.25, 0.4, 0.9), "metal"),
    ])
    tx: Tuple[float, float, float] = (0.3, 0.3, 1.5)        # access point
    rx: List[Tuple[float, float, float]] = field(default_factory=lambda: [(4.7, 3.7, 1.0)])

    def surfaces(self) -> List[Box]:
        L, W, H = self.size
        t = self.wall_thickness
        return [
            Box("floor", (L / 2, W / 2, -t / 2), (L / 2 + t, W / 2 + t, t / 2), "floor"),
            Box("ceiling", (L / 2, W / 2, H + t / 2), (L / 2 + t, W / 2 + t, t / 2), "ceiling"),
            Box("wall_x0", (-t / 2, W / 2, H / 2), (t / 2, W / 2, H / 2), "wall"),
            Box("wall_x1", (L + t / 2, W / 2, H / 2), (t / 2, W / 2, H / 2), "wall"),
            Box("wall_y0", (L / 2, -t / 2, H / 2), (L / 2 + t, t / 2, H / 2), "wall"),
            Box("wall_y1", (L / 2, W + t / 2, H / 2), (L / 2 + t, t / 2, H / 2), "wall"),
        ]


def _mat_xml(mid: str, kind: str, p, thickness: float, scattering: float = 0.0) -> str:
    sc = f'<float name="scattering_coefficient" value="{scattering}"/>' if scattering else ""
    if kind == "itu":
        return (f'<bsdf type="itu-radio-material" id="mat-{mid}"><string name="type" value="{p}"/>'
                f'<float name="thickness" value="{thickness}"/>{sc}</bsdf>')
    eps, sig = p
    return (f'<bsdf type="radio-material" id="mat-{mid}"><float name="relative_permittivity" value="{eps}"/>'
            f'<float name="conductivity" value="{sig}"/><float name="thickness" value="{thickness}"/>{sc}</bsdf>')


def _cube_xml(b: Box, yaw_deg: float = 0.0, ellipsoid: bool = False) -> str:
    """Box as a Mitsuba cube. A yaw is baked into the mesh at load time: rotating a loaded
    SceneObject (``obj.orientation``) moves the vertices but not the face normals in Sionna RT
    2.2, which silently breaks specular reflections from that object."""
    (cx, cy, cz), (hx, hy, hz) = b.centre, b.half
    rot = f'<rotate z="1" angle="{yaw_deg}"/>' if yaw_deg else ""
    if ellipsoid:
        head = (f'<shape type="ply" id="obj-{b.name}"><string name="filename" value="{SPHERE_PLY}"/>'
                f'<boolean name="face_normals" value="false"/>')
    else:
        head = f'<shape type="cube" id="obj-{b.name}"><boolean name="face_normals" value="true"/>'
    return (head +
            f'<transform name="to_world"><scale x="{hx}" y="{hy}" z="{hz}"/>{rot}'
            f'<translate x="{cx}" y="{cy}" z="{cz}"/></transform>'
            f'<ref id="mat-{b.material}" name="bsdf"/></shape>')


PERSON_MODELS = ("human3gpp", "box", "body", "ellip")


class SimRoom:
    """A Sionna RT scene for one room, with an optional person that can be moved cheaply.

    ``person="human3gpp"`` (default, recommended) uses the 3GPP TR 38.901 Rel-19 ISAC "human"
    sensing target: an absorbing cuboid (it shadows paths) with a scattering point whose radar
    cross-section follows the standard. Echo paths TX -> (walls) -> scattering point -> (walls) -> RX
    are traced coherently by ``RCSSolver``, so their phase follows the geometry exactly.

    The mesh models ("box", "body", "ellip") reflect through the surface material instead. They are
    kept for comparison: flat boxes act as mirrors and create strong wall-body-wall echoes at the
    maximum Doppler 2v/lambda, and curved meshes yield almost no specular paths in Sionna RT 2.2,
    so their echoes come only from Monte-Carlo diffuse scattering, which is not phase-coherent
    from packet to packet.
    """

    def __init__(self, spec: RoomSpec, person: str | None = "human3gpp", frequency: float = 5.21e9,
                 start_xy: Tuple[float, float] = (2.5, 2.0), yaw: float = 0.0,
                 body_scatter: float = BODY_SCATTER, samples: int = 300_000,
                 random_rcs: bool = False, seed: int = 1, rcs_samples: int = 1_000_000):
        if person is not None and person not in PERSON_MODELS:
            raise ValueError(f"person must be one of {PERSON_MODELS} or None")
        self.spec, self.person, self.frequency = spec, person, frequency
        self.body_scatter, self.samples, self.random_rcs, self.seed = body_scatter, samples, random_rcs, seed
        self.rcs_samples = rcs_samples
        self._build(start_xy, yaw)

    def _build(self, start_xy, yaw):
        spec, person, frequency = self.spec, self.person, self.frequency
        self.yaw = float(yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        mats = dict(spec.materials)
        mats["body"] = ("custom", (BODY_EPS, BODY_SIGMA))
        boxes = spec.surfaces() + list(spec.furniture)
        self.parts = PERSON_PARTS[person] if person in PERSON_PARTS else []
        pboxes = [Box(f"person_{name}", (start_xy[0] + c * off[0] - s * off[1], start_xy[1] + s * off[0] + c * off[1], off[2]),
                      half, "body") for name, off, half in self.parts]
        xml = ('<scene version="2.1.0">' + "".join(_mat_xml(k, kd, p, spec.wall_thickness if k in ("wall", "floor", "ceiling") else 0.05,
                                                           self.body_scatter if k == "body" else 0.0)
                                                  for k, (kd, p) in mats.items())
               + "".join(_cube_xml(b) for b in boxes)
               + "".join(_cube_xml(b, math.degrees(yaw), ellipsoid=(person or "").startswith("ellip")) for b in pboxes)
               + "</scene>")
        self.scene = load_scene_from_string(xml, merge_shapes=True, merge_shapes_exclude_regex="obj-person_.*")
        self.scene.frequency = frequency
        self.scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        self.scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        self.scene.add(Transmitter("ap", position=list(spec.tx)))
        for i, r in enumerate(spec.rx):
            self.scene.add(Receiver(f"rx{i}", position=list(r)))
        self.solver = PathSolver()
        self.target = None
        if person == "human3gpp":
            self.target = TR38901SensingTarget(
                name="human", object_type="human", position=mi.Point3f(float(start_xy[0]), float(start_xy[1]), 0.875),
                orientation=mi.Point3f(float(yaw), 0.0, 0.0),
                random_sigma_s=self.random_rcs, random_phases=self.random_rcs)
            self.scene.add(self.target)
            self.rcs_solver = RCSSolver()
        self.pose = (start_xy[0], start_xy[1], self.yaw)

    def set_person(self, x: float, y: float, yaw: float = 0.0) -> None:
        """Place the person's feet-centre at (x, y), facing yaw (radians, about +z)."""
        if not self.person:
            return
        if self.target is not None:              # point-scatterer model: rotation is harmless
            self.target.position = mi.Point3f(float(x), float(y), 0.875)
            if abs(yaw - self.yaw) > 1e-6:
                self.target.orientation = mi.Point3f(float(yaw), 0.0, 0.0)
                self.yaw = float(yaw)
            self.pose = (x, y, yaw)
            return
        if abs(yaw - self.yaw) > 1e-6:          # new heading: rebuild with the rotation baked in
            self._build((x, y), yaw)
            return
        c, s = math.cos(yaw), math.sin(yaw)
        for name, (dx, dy, dz), _ in self.parts:
            obj = self.scene.get(f"obj-person_{name}")
            obj.position = mi.Point3f(float(x + c * dx - s * dy), float(y + s * dx + c * dy), float(dz))
        self.pose = (x, y, yaw)

    def paths(self, max_depth: int = 3):
        return self.solver(self.scene, max_depth=max_depth, los=True, specular_reflection=True,
                           diffuse_reflection=self.body_scatter > 0 and self.person in PERSON_PARTS,
                           refraction=True, samples_per_src=self.samples, seed=self.seed)

    def echo_paths(self, max_depth: int = 3):
        """Paths through the person's scattering point (human3gpp model only), else None."""
        if self.target is None:
            return None
        return self.rcs_solver(self.scene, max_depth=max_depth, seed=self.seed,
                               samples_per_sp=self.rcs_samples, buffer_size_per_sp=self.rcs_samples)

    def cfr(self, freqs: np.ndarray, max_depth: int = 3) -> np.ndarray:
        """Channel frequency response (n_rx, n_freqs), complex, absolute delays kept.

        ``freqs`` are absolute RF frequencies [Hz]. Sionna's path coefficients already contain the
        carrier phase exp(-j 2 pi f_c tau), so the response must be evaluated at baseband offsets
        f - f_c; passing absolute frequencies would apply the carrier phase twice."""
        f = mi.Float(np.asarray(np.asarray(freqs, np.float64) - self.scene.frequency.numpy().item(), np.float32))
        out = 0
        for p in (self.paths(max_depth), self.echo_paths(max_depth)):
            if p is None:
                continue
            h = p.cfr(frequencies=f, normalize_delays=False, normalize=False, out_type="numpy")
            out = out + np.asarray(h).reshape(len(self.spec.rx), -1)
        return out

    def cir(self, max_depth: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """(amplitudes, delays) per path for receiver 0: complex a (n_paths,), tau [s] (n_paths,)."""
        p = self.paths(max_depth)
        a, tau = p.cir(normalize_delays=False, out_type="numpy")
        a = np.asarray(a).reshape(len(self.spec.rx), -1, *np.asarray(a).shape[-1:]) if False else np.asarray(a)
        return a, np.asarray(tau)


def wifi_subcarriers(bw_mhz: int = 80, fc: float = 5.21e9) -> np.ndarray:
    """Absolute subcarrier frequencies in Nexmon's order (FFT order 0..N/2-1, -N/2..-1 is applied later)."""
    n = {20: 64, 40: 128, 80: 256}[bw_mhz]
    k = np.arange(-n // 2, n // 2)
    return fc + k * 312.5e3
