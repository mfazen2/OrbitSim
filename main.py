import math
import os
import time
from collections import deque

os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"

# VisPy selects its Qt backend from the Qt bindings that are already imported.
# Importing PyQt6 here keeps `python main.py` consistent with `python GUI.py`.
try:
    import PyQt6.QtWidgets  # noqa: F401
except ImportError:
    pass

import cupy as cp
from cupy.cuda import pinned_memory
import numpy as np
from numba import cuda, float32


# ---------------------------------------------------------------------------
# Physics parameters
# ---------------------------------------------------------------------------
G = 6.674e-11
DEFAULT_N_BODIES = 10000
DEFAULT_CENTRAL_MASS = 256.0
DEFAULT_TIMESTEP = 30.0
DEFAULT_SOFT = 1e-3
BLOCK_SIZE = 128
MASSIVE_MASS_THRESHOLD = 10.0
MIN_BODY_PIXELS = 3.0
MAX_SUBSTEPS = 8
TRAIL_LENGTH = 500
DEFAULT_PRESIM_STEPS = 100
DEFAULT_PRESIM_SUBSTEPS = 8
SPAWN_SHAPES = ("Shell", "Sphere", "Disk", "Ring")
PRESET_NAMES = (
    "Solar-like System",
    "Binary Stars",
    "Galaxy Disk",
    "Collision Test",
)


# ---------------------------------------------------------------------------
# Orbit / spawn helpers
# ---------------------------------------------------------------------------
def get_orthonorm(n):
    """Return an orthonormal basis (tangent_x, tangent_y, n) for one vector."""
    n = cp.asarray(n, dtype=cp.float32)
    n = n / cp.maximum(cp.linalg.norm(n), cp.float32(1e-12))
    if float(cp.abs(n[0])) < 0.9:
        ref = cp.array([1.0, 0.0, 0.0], dtype=cp.float32)
    else:
        ref = cp.array([0.0, 1.0, 0.0], dtype=cp.float32)
    tang_x = cp.cross(ref, n)
    if float(cp.linalg.norm(tang_x)) < 1e-8:
        ref = cp.array([0.0, 0.0, 1.0], dtype=cp.float32)
        tang_x = cp.cross(ref, n)
    tang_x = tang_x / cp.maximum(cp.linalg.norm(tang_x), cp.float32(1e-12))
    tang_y = -cp.cross(n, tang_x)
    return tang_x, tang_y, n


def get_orthonorm_batch(vectors):
    """Vectorized version of get_orthonorm for an (N, 3) array of vectors."""
    vectors = cp.asarray(vectors, dtype=cp.float32)
    norms = cp.linalg.norm(vectors, axis=1, keepdims=True)
    n = vectors / cp.maximum(norms, cp.float32(1e-12))

    use_x = cp.abs(n[:, 0]) < cp.float32(0.9)
    ref = cp.empty_like(n)
    ref[:, 0] = cp.where(use_x, cp.float32(1.0), cp.float32(0.0))
    ref[:, 1] = cp.where(use_x, cp.float32(0.0), cp.float32(1.0))
    ref[:, 2] = cp.float32(0.0)

    tang_x = cp.cross(ref, n)
    tang_norm = cp.linalg.norm(tang_x, axis=1, keepdims=True)
    fallback = tang_norm[:, 0] < cp.float32(1e-8)

    alt_ref = cp.zeros_like(n)
    alt_ref[:, 2] = cp.float32(1.0)
    tang_alt = cp.cross(alt_ref, n)
    tang_x = cp.where(fallback[:, None], tang_alt, tang_x)
    tang_x = tang_x / cp.maximum(
        cp.linalg.norm(tang_x, axis=1, keepdims=True), cp.float32(1e-12)
    )
    tang_y = -cp.cross(n, tang_x)
    return tang_x, tang_y, n


def _generate_spawn_positions(
    num, shape, inner_radius, outer_radius, inclination_deg
):
    """Generate spawn offsets around the origin and an optional plane normal."""
    if shape not in SPAWN_SHAPES:
        raise ValueError(
            f"Unknown spawn shape '{shape}'. Expected one of {SPAWN_SHAPES}"
        )

    inc = math.radians(float(inclination_deg))
    cos_i = math.cos(inc)
    sin_i = math.sin(inc)

    if shape in ("Shell", "Sphere"):
        directions = cp.random.randn(num, 3).astype(cp.float32)
        dir_norms = cp.linalg.norm(directions, axis=1, keepdims=True)
        safe_norms = cp.maximum(dir_norms, cp.float32(1e-12))
        directions = directions / safe_norms
        directions = cp.where(
            dir_norms > cp.float32(0.0),
            directions,
            cp.array([1.0, 0.0, 0.0], dtype=cp.float32),
        )
        u = cp.random.uniform(0.0, 1.0, size=num).astype(cp.float32)
        if shape == "Shell":
            radii = inner_radius + (outer_radius - inner_radius) * u
        else:
            r_in3 = inner_radius**3
            r_out3 = outer_radius**3
            radii = cp.cbrt(r_in3 + (r_out3 - r_in3) * u)
        positions = directions * radii[:, None]
        normal = None
    else:
        theta = cp.random.uniform(
            0.0, 2.0 * math.pi, size=num
        ).astype(cp.float32)
        u = cp.random.uniform(0.0, 1.0, size=num).astype(cp.float32)
        if shape == "Disk":
            radii = cp.sqrt(
                cp.float32(inner_radius**2)
                + cp.float32(outer_radius**2 - inner_radius**2) * u
            )
        else:  # Ring
            radii = cp.float32(inner_radius) + cp.float32(
                outer_radius - inner_radius
            ) * u
        x = radii * cp.cos(theta)
        y = radii * cp.sin(theta)
        z = cp.zeros_like(x)
        xr = x
        yr = y * cp.float32(cos_i) - z * cp.float32(sin_i)
        zr = y * cp.float32(sin_i) + z * cp.float32(cos_i)
        positions = cp.stack([xr, yr, zr], axis=1).astype(cp.float32)
        normal = cp.array([0.0, -sin_i, cos_i], dtype=cp.float32)

    return positions.astype(cp.float32), normal


def _circular_orbit_velocities(
    positions,
    central_pos,
    central_mass,
    normal=None,
    gravitational_constant=G,
):
    """Compute circular-orbit velocities around central_pos."""
    r_vec = positions - central_pos
    r_mag = cp.linalg.norm(r_vec, axis=1)
    safe_r = cp.maximum(r_mag, cp.float32(1e-12))
    orbital_speed = cp.sqrt(
        cp.float32(gravitational_constant) * central_mass / safe_r
    )

    if normal is not None:
        n_vec = cp.asarray(normal, dtype=cp.float32)
        n_broadcast = cp.broadcast_to(n_vec, r_vec.shape)
        tang = cp.cross(n_broadcast, r_vec)
        tang_norm = cp.linalg.norm(tang, axis=1, keepdims=True)
        fallback = tang_norm[:, 0] < cp.float32(1e-6)
        tang_alt, _, _ = get_orthonorm_batch(r_vec)
        tang = cp.where(fallback[:, None], tang_alt, tang)
        tang = tang / cp.maximum(
            cp.linalg.norm(tang, axis=1, keepdims=True), cp.float32(1e-12)
        )
    else:
        tang, _, _ = get_orthonorm_batch(r_vec)
    return (tang * orbital_speed[:, None]).astype(cp.float32)


def initialize_orbits(
    positions, velocities, masses, central_index=0, gravitational_constant=G
):
    """Assign circular-orbit velocities around the central body."""
    n = positions.shape[0]
    if n == 0:
        return

    r = positions - positions[central_index : central_index + 1]
    r_mag = cp.linalg.norm(r, axis=1)
    valid = r_mag > cp.float32(0.0)
    safe_r = cp.where(valid, r_mag, cp.float32(1.0))

    central_mass = masses[central_index : central_index + 1]
    orbital_speed = cp.sqrt(
        cp.float32(gravitational_constant) * central_mass / safe_r
    )
    tang_x, _, _ = get_orthonorm_batch(r)
    new_velocities = tang_x * orbital_speed[:, None]

    mask = valid.copy()
    mask[central_index] = False
    velocities[mask] = new_velocities[mask]


def _small_body_radii(masses):
    return (
        cp.log1p(masses * cp.float32(100.0)) * cp.float32(7.5)
    ).astype(cp.float32)


# ---------------------------------------------------------------------------
# CUDA kernels
# ---------------------------------------------------------------------------
@cuda.jit
def corrector(coords, rads, start_index):
    """Push overlapping bodies apart.

    Only bodies at indices >= start_index are moved (each thread writes only
    its own row, avoiding the write race in the previous implementation).
    """
    i = cuda.grid(1) + start_index
    n = coords.shape[0]
    if i >= n or rads[i] == 0:
        return

    xi = coords[i, 0]
    yi = coords[i, 1]
    zi = coords[i, 2]
    radius_i = rads[i]
    move_x = float32(0.0)
    move_y = float32(0.0)
    move_z = float32(0.0)

    for j in range(n):
        if i == j or j == 0:
            continue
        dx = xi - coords[j, 0]
        dy = yi - coords[j, 1]
        dz = zi - coords[j, 2]
        min_dist = radius_i + rads[j]
        dist_sqr = dx * dx + dy * dy + dz * dz + float32(1e-12)
        if dist_sqr < min_dist * min_dist:
            dist = math.sqrt(dist_sqr)
            push = (min_dist - dist) * float32(0.5)
            inv_dist = float32(1.0) / dist
            move_x += dx * inv_dist * push
            move_y += dy * inv_dist * push
            move_z += dz * inv_dist * push

    coords[i, 0] = xi + move_x
    coords[i, 1] = yi + move_y
    coords[i, 2] = zi + move_z


@cuda.jit
def nbody_shared_mem_kernel(
    positions,
    velocities,
    accelerations,
    masses,
    n,
    softening_sq,
    grav_const,
    smoothing_len,
    damping_rate,
    damping_dt,
    final_kick_dt,
):
    """Compute tiled gravitational accelerations with close-approach damping.

    ``smoothing_len`` adds a gravitational softening length so extremely close
    encounters do not produce unbounded accelerations. Within twice that
    length, a momentum-conserving pairwise velocity impulse damps relative
    motion so tight slingshots are less likely to eject bodies.

    The damping impulse uses the analytic exponential decay factor
    ``1 - exp(-k * dt)`` for the pairwise relative velocity. This makes the
    drag timestep-independent and unconditionally stable even at very large
    timesteps, unlike an explicit drag acceleration which reverses the
    relative velocity (and injects energy) once ``dt * k > 2``.

    If ``final_kick_dt`` is non-zero the kernel also performs the second half
    ``v += final_kick_dt * a`` kick of a velocity-Verlet step, allowing the
    force evaluation and final kick to share one pass over all pairs.
    """
    s_pos = cuda.shared.array((128, 3), float32)
    s_vel = cuda.shared.array((128, 3), float32)
    s_mass = cuda.shared.array(128, float32)

    i = cuda.grid(1)
    active = i < n

    tx = cuda.threadIdx.x
    tile_size = cuda.blockDim.x
    soft_sq = float32(softening_sq)
    smooth_len = float32(smoothing_len)
    smooth_sq = soft_sq + smooth_len * smooth_len
    g = float32(grav_const)
    damp_rate = float32(damping_rate)
    damp_dt = float32(damping_dt)
    kick_dt = float32(final_kick_dt)
    damp_radius = float32(2.0) * smooth_len
    damp_sq = damp_radius * damp_radius
    has_damping = damp_rate > 0 and damp_dt > 0 and damp_radius > 0
    if damp_radius > 0:
        inv_damp_radius = float32(1.0) / damp_radius
    else:
        inv_damp_radius = float32(0.0)

    ax = float32(0.0)
    ay = float32(0.0)
    az = float32(0.0)
    dvx = float32(0.0)
    dvy = float32(0.0)
    dvz = float32(0.0)
    xi = float32(0.0)
    yi = float32(0.0)
    zi = float32(0.0)
    vxi = float32(0.0)
    vyi = float32(0.0)
    vzi = float32(0.0)
    mi = float32(0.0)
    if active:
        xi = positions[i, 0]
        yi = positions[i, 1]
        zi = positions[i, 2]
        vxi = velocities[i, 0]
        vyi = velocities[i, 1]
        vzi = velocities[i, 2]
        mi = masses[i]

    for tile in range((n + tile_size - 1) // tile_size):
        idx = tile * tile_size + tx
        if idx < n:
            s_pos[tx, 0] = positions[idx, 0]
            s_pos[tx, 1] = positions[idx, 1]
            s_pos[tx, 2] = positions[idx, 2]
            s_vel[tx, 0] = velocities[idx, 0]
            s_vel[tx, 1] = velocities[idx, 1]
            s_vel[tx, 2] = velocities[idx, 2]
            s_mass[tx] = masses[idx]
        else:
            s_pos[tx, 0] = float32(0.0)
            s_pos[tx, 1] = float32(0.0)
            s_pos[tx, 2] = float32(0.0)
            s_vel[tx, 0] = float32(0.0)
            s_vel[tx, 1] = float32(0.0)
            s_vel[tx, 2] = float32(0.0)
            s_mass[tx] = float32(0.0)
        cuda.syncthreads()

        if active:
            for j in range(tile_size):
                jdx = tile * tile_size + j
                if jdx < n and jdx != i:
                    dx = s_pos[j, 0] - xi
                    dy = s_pos[j, 1] - yi
                    dz = s_pos[j, 2] - zi
                    raw_dist_sqr = dx * dx + dy * dy + dz * dz
                    dist_sqr = raw_dist_sqr + smooth_sq
                    inv_dist = float32(1.0) / math.sqrt(dist_sqr)
                    s = g * s_mass[j] * inv_dist * inv_dist * inv_dist
                    ax += dx * s
                    ay += dy * s
                    az += dz * s

                    if has_damping and raw_dist_sqr < damp_sq:
                        raw_dist = math.sqrt(raw_dist_sqr)
                        closeness = (
                            float32(1.0) - raw_dist * inv_damp_radius
                        )
                        if closeness > 0:
                            mj = s_mass[j]
                            k = damp_rate * closeness * closeness
                            # Exponential decay of the pairwise relative
                            # velocity over this timestep (exact for one pair,
                            # momentum-conserving and stable for any dt).
                            alpha = float32(1.0) - math.exp(-k * damp_dt)
                            weight = alpha * (
                                mj / (mi + mj + float32(1e-20))
                            )
                            dvx -= weight * (vxi - s_vel[j, 0])
                            dvy -= weight * (vyi - s_vel[j, 1])
                            dvz -= weight * (vzi - s_vel[j, 2])
        cuda.syncthreads()

    if active:
        accelerations[i, 0] = ax
        accelerations[i, 1] = ay
        accelerations[i, 2] = az
        if kick_dt != 0:
            velocities[i, 0] = vxi + kick_dt * ax + dvx
            velocities[i, 1] = vyi + kick_dt * ay + dvy
            velocities[i, 2] = vzi + kick_dt * az + dvz


@cuda.jit
def integrate_kernel(positions, velocities, accelerations, n, dt):
    """Kick-drift half of a velocity-Verlet (leapfrog) step."""
    i = cuda.grid(1)
    if i >= n:
        return

    step_dt = float32(dt)
    half_dt = step_dt * float32(0.5)
    vx = velocities[i, 0] + accelerations[i, 0] * half_dt
    vy = velocities[i, 1] + accelerations[i, 1] * half_dt
    vz = velocities[i, 2] + accelerations[i, 2] * half_dt

    velocities[i, 0] = vx
    velocities[i, 1] = vy
    velocities[i, 2] = vz

    positions[i, 0] += vx * step_dt
    positions[i, 1] += vy * step_dt
    positions[i, 2] += vz * step_dt


# ---------------------------------------------------------------------------
# Simulation state
# ---------------------------------------------------------------------------
class Simulation:
    """Owns all GPU simulation arrays, streams, and collision state."""

    def __init__(
        self,
        n_bodies=DEFAULT_N_BODIES,
        timestep=DEFAULT_TIMESTEP,
        gravitational_constant=G,
        soft=DEFAULT_SOFT,
        init_orbits=True,
        close_smoothing=25.0,
        close_damping=0.01,
        pre_simulate=False,
        pre_simulate_steps=DEFAULT_PRESIM_STEPS,
        pre_simulate_substeps=DEFAULT_PRESIM_SUBSTEPS,
    ):
        n_bodies = int(n_bodies)
        if n_bodies < 1:
            raise ValueError("n_bodies must be at least 1")

        self.timestep = float(timestep)
        self.G = float(gravitational_constant)
        self.soft = float(soft)
        self.softening_sq = self.soft * self.soft
        self.close_smoothing = max(0.0, float(close_smoothing))
        self.close_damping = max(0.0, float(close_damping))
        self.pre_simulate_enabled = bool(pre_simulate)
        self.pre_simulate_steps = max(0, int(pre_simulate_steps))
        self.pre_simulate_substeps = max(1, int(pre_simulate_substeps))
        self.central_index = 0

        # compute_stream is intentionally a blocking stream so work launched on
        # the default stream (e.g. array resizing during insertion) is ordered
        # before simulation kernels.
        self.compute_stream = cp.cuda.Stream()
        self.transfer_stream = cp.cuda.Stream(non_blocking=True)
        self.static_version = 0

        self.collision_enabled = False
        self.merge_count = 0
        self.alive_count = n_bodies
        self.current_preset = None
        self._collision_buffers = None
        self._collision_pinned = None
        self._accel_valid = False
        self._accel_force_key = None

        self._set_random_state(n_bodies, init_orbits=init_orbits)

    @property
    def n_bodies(self):
        return int(self.positions.shape[0])

    # -- state construction -------------------------------------------------
    def _make_random_state(self, n_bodies):
        positions = (
            cp.random.randn(n_bodies, 3).astype(cp.float32) * cp.float32(4500.0)
        )
        velocities = (
            cp.random.randn(n_bodies, 3).astype(cp.float32) * cp.float32(0.0025)
        )
        positions[0] = cp.array([0.0, 0.0, 0.0], dtype=cp.float32)
        velocities[0] = cp.array([0.0, 0.0, 0.0], dtype=cp.float32)

        masses = cp.random.rand(n_bodies).astype(cp.float32)
        masses[0] = cp.float32(DEFAULT_CENTRAL_MASS)

        radii = (masses * cp.float32(10.0)).astype(cp.float32)
        radii[1:] = _small_body_radii(masses[1:])
        radii[0] = radii[0] * cp.float32(0.25)

        colors = cp.random.rand(n_bodies, 4).astype(cp.float32)
        colors[:, 3] = cp.float32(1.0)
        colors[0, 0:3] = cp.array([1.0, 1.0, 0.0], dtype=cp.float32)
        return positions, velocities, masses, radii, colors

    def _set_state(
        self,
        positions,
        velocities,
        masses,
        radii,
        colors,
        init_orbits=False,
        run_corrector=False,
        start_corrector=0,
    ):
        self.positions = cp.asarray(positions, dtype=cp.float32)
        self.velocities = cp.asarray(velocities, dtype=cp.float32)
        self.masses = cp.asarray(masses, dtype=cp.float32)
        self.radii = cp.asarray(radii, dtype=cp.float32)
        self.colors = cp.asarray(colors, dtype=cp.float32)
        n = int(self.positions.shape[0])

        self.alive = cp.ones(n, dtype=cp.float32)
        self.alive_count = n
        self.merge_count = 0
        self.initial_n_bodies = n
        self.n_alive = cp.array([n], dtype=cp.int32)
        self.accelerations = cp.zeros((n, 3), dtype=cp.float32)

        self._collision_buffers = None
        self._collision_pinned = None
        self._accel_valid = False
        self._accel_force_key = None

        if run_corrector:
            threads = 64
            blocks = (n - start_corrector + threads - 1) // threads
            if blocks > 0:
                corrector[blocks, threads](
                    self.positions, self.radii, start_corrector
                )

        if init_orbits:
            initialize_orbits(
                self.positions,
                self.velocities,
                self.masses,
                central_index=self.central_index,
                gravitational_constant=self.G,
            )

        self.static_version += 1

    def _set_random_state(self, n_bodies, init_orbits=True):
        positions, velocities, masses, radii, colors = self._make_random_state(
            n_bodies
        )
        self.current_preset = None
        self._set_state(
            positions,
            velocities,
            masses,
            radii,
            colors,
            init_orbits=init_orbits,
            run_corrector=True,
        )
        if self.pre_simulate_enabled and self.pre_simulate_steps > 0:
            self.pre_simulate()

    def reset(self):
        if self.current_preset is not None:
            self.load_preset(self.current_preset)
        else:
            self._set_random_state(self.initial_n_bodies, init_orbits=True)

    # -- presets ------------------------------------------------------------
    def load_preset(self, name):
        if name not in PRESET_NAMES:
            raise ValueError(
                f"Unknown scenario '{name}'. Expected one of {PRESET_NAMES}"
            )

        if name == "Solar-like System":
            # A small, ordered planetary system: one star plus a handful of
            # distinct planets on widely separated circular orbits. This is
            # intentionally very different from the many-particle Galaxy Disk.
            orbit_radii = np.array(
                [700.0, 1200.0, 1700.0, 2250.0, 2850.0, 3500.0, 4150.0, 4800.0],
                dtype=np.float32,
            )
            phases = np.array(
                [0.0, 1.3, 2.7, 4.1, 5.2, 0.8, 2.1, 3.6],
                dtype=np.float32,
            )
            planet_masses = np.array(
                [0.5, 2.0, 3.0, 1.0, 12.0, 8.0, 5.0, 6.0],
                dtype=np.float32,
            )
            planet_colors = np.array(
                [
                    [1.00, 1.00, 1.00, 1.0],
                    [1.00, 0.80, 0.48, 1.0],
                    [0.48, 0.78, 1.00, 1.0],
                    [1.00, 0.48, 0.42, 1.0],
                    [1.00, 0.92, 0.72, 1.0],
                    [1.00, 0.98, 0.80, 1.0],
                    [0.62, 1.00, 1.00, 1.0],
                    [0.58, 0.72, 1.00, 1.0],
                ],
                dtype=np.float32,
            )
            n_other = orbit_radii.size
            n = n_other + 1
            planet_xy = np.stack(
                [
                    orbit_radii * np.cos(phases),
                    orbit_radii * np.sin(phases),
                    np.zeros(n_other, dtype=np.float32),
                ],
                axis=1,
            ).astype(np.float32)
            offset = cp.asarray(planet_xy)
            normal = cp.array([0.0, 0.0, 1.0], dtype=cp.float32)

            positions = cp.zeros((n, 3), dtype=cp.float32)
            positions[1:] = offset
            velocities = cp.zeros((n, 3), dtype=cp.float32)
            velocities[1:] = _circular_orbit_velocities(
                offset,
                cp.zeros((1, 3), dtype=cp.float32),
                cp.float32(DEFAULT_CENTRAL_MASS),
                normal,
                self.G,
            )
            masses = cp.empty(n, dtype=cp.float32)
            masses[0] = cp.float32(DEFAULT_CENTRAL_MASS)
            masses[1:] = cp.asarray(planet_masses)
            radii = cp.empty(n, dtype=cp.float32)
            radii[0] = cp.float32(DEFAULT_CENTRAL_MASS * 10.0 * 0.25)
            radii[1:] = _small_body_radii(masses[1:])
            colors = cp.zeros((n, 4), dtype=cp.float32)
            colors[0] = cp.array([1.0, 0.85, 0.2, 1.0], dtype=cp.float32)
            colors[1:] = cp.asarray(planet_colors)

        elif name == "Binary Stars":
            n_other = 600
            sep = 1200.0
            star_mass = 128.0
            n = n_other + 2
            offset, normal = _generate_spawn_positions(
                n_other, "Disk", 2200.0, 6000.0, 0.0
            )
            positions = cp.zeros((n, 3), dtype=cp.float32)
            positions[0] = cp.array([-sep / 2.0, 0.0, 0.0], dtype=cp.float32)
            positions[1] = cp.array([sep / 2.0, 0.0, 0.0], dtype=cp.float32)
            positions[2:] = offset
            v_each = math.sqrt(self.G * star_mass / (2.0 * sep))
            velocities = cp.zeros((n, 3), dtype=cp.float32)
            velocities[0] = cp.array([0.0, -v_each, 0.0], dtype=cp.float32)
            velocities[1] = cp.array([0.0, v_each, 0.0], dtype=cp.float32)
            velocities[2:] = _circular_orbit_velocities(
                offset,
                cp.zeros((1, 3), dtype=cp.float32),
                cp.float32(2.0 * star_mass),
                normal,
                self.G,
            )
            masses = cp.empty(n, dtype=cp.float32)
            masses[0] = cp.float32(star_mass)
            masses[1] = cp.float32(star_mass)
            masses[2:] = cp.random.uniform(
                0.01, 1.0, size=n_other
            ).astype(cp.float32)
            radii = cp.empty(n, dtype=cp.float32)
            radii[0] = cp.float32(star_mass * 2.5)
            radii[1] = cp.float32(star_mass * 2.5)
            radii[2:] = _small_body_radii(masses[2:])
            colors = cp.random.rand(n, 4).astype(cp.float32)
            colors[:, 3] = cp.float32(1.0)
            colors[0] = cp.array([1.0, 0.55, 0.15, 1.0], dtype=cp.float32)
            colors[1] = cp.array([0.55, 0.75, 1.0, 1.0], dtype=cp.float32)

        elif name == "Galaxy Disk":
            n_other = 1499
            n = n_other + 1
            offset, normal = _generate_spawn_positions(
                n_other, "Disk", 500.0, 6500.0, 20.0
            )
            positions = cp.zeros((n, 3), dtype=cp.float32)
            positions[1:] = offset
            velocities = cp.zeros((n, 3), dtype=cp.float32)
            velocities[1:] = _circular_orbit_velocities(
                offset,
                cp.zeros((1, 3), dtype=cp.float32),
                cp.float32(DEFAULT_CENTRAL_MASS),
                normal,
                self.G,
            )
            masses = cp.empty(n, dtype=cp.float32)
            masses[0] = cp.float32(DEFAULT_CENTRAL_MASS)
            masses[1:] = cp.random.uniform(
                0.01, 2.0, size=n_other
            ).astype(cp.float32)
            radii = cp.empty(n, dtype=cp.float32)
            radii[0] = cp.float32(DEFAULT_CENTRAL_MASS * 10.0 * 0.25)
            radii[1:] = _small_body_radii(masses[1:])
            colors = cp.empty((n, 4), dtype=cp.float32)
            colors[:, 0] = 0.45 + 0.4 * cp.random.rand(n)
            colors[:, 1] = 0.55 + 0.4 * cp.random.rand(n)
            colors[:, 2] = 0.8 + 0.2 * cp.random.rand(n)
            colors[:, 3] = 1.0
            colors[0] = cp.array([1.0, 0.9, 0.4, 1.0], dtype=cp.float32)

        else:  # Collision Test
            n = 12
            left_core = cp.array([-800.0, 0.0, 0.0], dtype=cp.float32)
            right_core = cp.array([800.0, 0.0, 0.0], dtype=cp.float32)
            positions = cp.empty((n, 3), dtype=cp.float32)
            positions[0] = left_core
            positions[6] = right_core
            positions[1:6] = left_core + cp.random.randn(
                5, 3
            ).astype(cp.float32) * cp.float32(70.0)
            positions[7:12] = right_core + cp.random.randn(
                5, 3
            ).astype(cp.float32) * cp.float32(70.0)

            velocities = cp.empty((n, 3), dtype=cp.float32)
            velocities[0:6] = cp.array([1.0, 0.0, 0.0], dtype=cp.float32)
            velocities[6:12] = cp.array([-1.0, 0.0, 0.0], dtype=cp.float32)
            velocities += cp.random.randn(12, 3).astype(
                cp.float32
            ) * cp.float32(0.02)

            masses = cp.empty(n, dtype=cp.float32)
            masses[0] = cp.float32(50.0)
            masses[6] = cp.float32(50.0)
            others = cp.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11])
            masses[others] = cp.random.uniform(
                5.0, 15.0, size=10
            ).astype(cp.float32)
            radii = _small_body_radii(masses)
            radii[0] = cp.float32(50.0 * 2.5)
            radii[6] = cp.float32(50.0 * 2.5)

            colors = cp.empty((n, 4), dtype=cp.float32)
            colors[0:6, 0] = 1.0
            colors[0:6, 1] = 0.35 + 0.3 * cp.random.rand(6)
            colors[0:6, 2] = 0.2
            colors[6:12, 0] = 0.2
            colors[6:12, 1] = 0.45 + 0.25 * cp.random.rand(6)
            colors[6:12, 2] = 1.0
            colors[:, 3] = 1.0
            colors[0] = cp.array([1.0, 0.9, 0.25, 1.0], dtype=cp.float32)
            colors[6] = cp.array([0.7, 0.9, 1.0, 1.0], dtype=cp.float32)

        self._set_state(
            positions,
            velocities,
            masses,
            radii,
            colors,
            init_orbits=False,
            run_corrector=False,
        )
        self.current_preset = name
        if name == "Collision Test":
            self.collision_enabled = True
        if self.pre_simulate_enabled and self.pre_simulate_steps > 0:
            self.pre_simulate()

    # -- stepping -----------------------------------------------------------
    def _force_key(self):
        return (
            float(self.G),
            float(self.softening_sq),
            float(self.close_smoothing),
        )

    def _launch_force_kernel(
        self, n, blocks, damping_dt=0.0, final_kick_dt=0.0
    ):
        nbody_shared_mem_kernel[blocks, BLOCK_SIZE](
            self.positions,
            self.velocities,
            self.accelerations,
            self.masses,
            n,
            self.softening_sq,
            self.G,
            self.close_smoothing,
            self.close_damping,
            damping_dt,
            final_kick_dt,
        )

    def _ensure_accelerations(self, n, blocks):
        key = self._force_key()
        if not self._accel_valid or self._accel_force_key != key:
            # Initial pass only evaluates gravity at the current positions.
            self._launch_force_kernel(n, blocks, 0.0, 0.0)
            self._accel_valid = True
            self._accel_force_key = key

    def _advance(self, dt, resolve_collisions=True):
        """Advance one velocity-Verlet step with the supplied timestep."""
        dt = float(dt)
        if dt <= 0.0:
            return
        n = int(self.positions.shape[0])
        blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        key = self._force_key()
        with self.compute_stream:
            self._ensure_accelerations(n, blocks)
            # Kick-drift: v_half = v + 0.5*dt*a, x_new = x + dt*v_half.
            integrate_kernel[blocks, BLOCK_SIZE](
                self.positions,
                self.velocities,
                self.accelerations,
                n,
                dt,
            )
            # Force at x_new, apply close-approach damping impulse, and perform
            # the final velocity kick (v_new = v_half + 0.5*dt*a_new + drag).
            self._launch_force_kernel(
                n, blocks, damping_dt=dt, final_kick_dt=0.5 * dt
            )
            self._accel_valid = True
            self._accel_force_key = key
        if resolve_collisions and self.collision_enabled:
            self._resolve_collisions()

    def step(self):
        self._advance(self.timestep, resolve_collisions=True)

    def pre_simulate(
        self, steps=None, substeps=None, timestep=None, synchronize=True
    ):
        """Advance the current system with a finer internal timestep.

        ``steps`` logical steps are simulated at the current (or supplied)
        ``timestep``, with each step split into ``substeps`` internal steps for
        higher accuracy. The simulation's configured timestep is not changed.
        """
        if steps is None:
            steps = self.pre_simulate_steps
        if substeps is None:
            substeps = self.pre_simulate_substeps
        if timestep is None:
            timestep = self.timestep
        steps = max(0, int(steps))
        substeps = max(1, int(substeps))
        timestep = float(timestep)
        if steps == 0 or timestep <= 0.0:
            return

        sub_dt = timestep / substeps
        for _ in range(steps):
            for _ in range(substeps):
                self._advance(sub_dt, resolve_collisions=True)
        if synchronize:
            self.compute_stream.synchronize()

    def pre_simulate_current(self, steps=None, substeps=None, timestep=None):
        """Public alias for running a high-accuracy pre-simulation now."""
        self.pre_simulate(
            steps=steps,
            substeps=substeps,
            timestep=timestep,
            synchronize=True,
        )

    # -- collision merging (CPU spatial hash) -------------------------------
    def _ensure_collision_buffers(self, n):
        if (
            self._collision_buffers is not None
            and self._collision_buffers["pos"].shape[0] == n
        ):
            return

        pinned = []
        pos_mem = pinned_memory.alloc_pinned_memory(n * 3 * 4)
        vel_mem = pinned_memory.alloc_pinned_memory(n * 3 * 4)
        mass_mem = pinned_memory.alloc_pinned_memory(n * 4)
        rad_mem = pinned_memory.alloc_pinned_memory(n * 4)
        alive_mem = pinned_memory.alloc_pinned_memory(n * 4)
        pinned.extend([pos_mem, vel_mem, mass_mem, rad_mem, alive_mem])

        self._collision_pinned = pinned
        self._collision_buffers = {
            "pos": np.ndarray((n, 3), dtype=np.float32, buffer=pos_mem),
            "vel": np.ndarray((n, 3), dtype=np.float32, buffer=vel_mem),
            "mass": np.ndarray((n,), dtype=np.float32, buffer=mass_mem),
            "rad": np.ndarray((n,), dtype=np.float32, buffer=rad_mem),
            "alive": np.ndarray((n,), dtype=np.float32, buffer=alive_mem),
        }

    def _resolve_collisions(self):
        n = int(self.positions.shape[0])
        if n < 2:
            return

        self.compute_stream.synchronize()
        self._ensure_collision_buffers(n)
        buf = self._collision_buffers
        self.positions.get(out=buf["pos"])
        self.velocities.get(out=buf["vel"])
        self.masses.get(out=buf["mass"])
        self.radii.get(out=buf["rad"])
        self.alive.get(out=buf["alive"])

        merges = self._merge_collisions_cpu(
            buf["pos"], buf["vel"], buf["mass"], buf["rad"], buf["alive"]
        )
        if merges <= 0:
            return

        # Upload merged state and keep GPU-side counters/version in sync.
        self.positions.set(buf["pos"])
        self.velocities.set(buf["vel"])
        self.masses.set(buf["mass"])
        self.radii.set(buf["rad"])
        self.alive.set(buf["alive"])
        cp.cuda.Device().synchronize()
        self.alive_count = max(0, self.alive_count - merges)
        self.merge_count += merges
        self.n_alive[0] = self.alive_count
        self.static_version += 1
        self._accel_valid = False

    @staticmethod
    def _merge_collisions_cpu(pos, vel, mass, rad, alive):
        """Merge overlapping bodies using a uniform spatial hash.

        Uses the same collision rule as the original kernel:
        distance < (radius_i + radius_j) / 2.2. The central body (index 0)
        absorbs bodies it collides with; otherwise the lower index survives.
        """
        n = pos.shape[0]
        if n < 2:
            return 0

        active = (alive > 0.5) & (rad > 0.0)
        if int(active.sum()) < 2:
            return 0

        merges = 0

        def merge_into(i, j):
            nonlocal merges
            mi = float(mass[i])
            mj = float(mass[j])
            total = mi + mj
            if total > 0.0:
                vel[i] = (mi * vel[i] + mj * vel[j]) / total
                mass[i] = total
            ri = float(rad[i])
            rj = float(rad[j])
            rad[i] = (ri * ri * ri + rj * rj * rj) ** (1.0 / 3.0)
            mass[j] = 0.0
            rad[j] = 0.0
            alive[j] = 0.0
            pos[j] = 1e9
            vel[j] = 0.0
            active[j] = False
            merges += 1

        # Central body collisions (O(N) per step, vectorized prefilter).
        if active[0]:
            diffs = pos[1:] - pos[0]
            dist_sq = np.einsum("ij,ij->i", diffs, diffs)
            min_dist = (rad[0] + rad[1:]) / 2.2
            hits = np.flatnonzero(
                active[1:] & (dist_sq < min_dist * min_dist)
            ) + 1
            for j in hits:
                if active[j]:
                    merge_into(0, j)

        # Non-central bodies: uniform spatial hash.
        idx = np.flatnonzero(active)
        idx = idx[idx != 0]
        if idx.size >= 2:
            max_r = float(rad[idx].max())
            if max_r > 0.0:
                cell_size = max(2.0 * max_r / 2.2, 1e-6)
                cells = np.floor(pos[idx] / cell_size).astype(np.int64)
                grid = {}
                cell_by_body = {}
                for local, body in enumerate(idx):
                    cx, cy, cz = (
                        int(cells[local, 0]),
                        int(cells[local, 1]),
                        int(cells[local, 2]),
                    )
                    key = (cx, cy, cz)
                    grid.setdefault(key, []).append(int(body))
                    cell_by_body[int(body)] = key

                for i in idx:
                    i = int(i)
                    if not active[i]:
                        continue
                    cx, cy, cz = cell_by_body[i]
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for dz in (-1, 0, 1):
                                bucket = grid.get((cx + dx, cy + dy, cz + dz))
                                if not bucket:
                                    continue
                                for j in bucket:
                                    if j <= i or not active[j]:
                                        continue
                                    ddx = pos[j, 0] - pos[i, 0]
                                    ddy = pos[j, 1] - pos[i, 1]
                                    ddz = pos[j, 2] - pos[i, 2]
                                    dist_sq = ddx * ddx + ddy * ddy + ddz * ddz
                                    min_d = (rad[i] + rad[j]) / 2.2
                                    if dist_sq < min_d * min_d:
                                        merge_into(i, j)

        # Normalize any float64 results back to float32 in place.
        mass[:] = mass.astype(np.float32)
        rad[:] = rad.astype(np.float32)
        vel[:] = vel.astype(np.float32)
        return merges

    # -- insertion ----------------------------------------------------------
    def insert_objects(
        self,
        num,
        mass,
        velocity,
        mode="Random Velocity",
        spawn_shape="Shell",
        inner_radius=3000.0,
        outer_radius=5000.0,
        inclination=0.0,
    ):
        """Add new bodies to the simulation using vectorized GPU operations."""
        if isinstance(num, bool):
            raise ValueError("Number of objects must be a positive integer")
        try:
            num = int(num)
        except (TypeError, ValueError) as exc:
            raise ValueError("Number of objects must be a positive integer") from exc
        if num < 1:
            raise ValueError("Number of objects must be at least 1")

        try:
            mass = float(mass)
        except (TypeError, ValueError) as exc:
            raise ValueError("Mass must be a finite positive number") from exc
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("Mass must be a finite positive number")

        try:
            velocity = tuple(float(v) for v in velocity)
        except (TypeError, ValueError) as exc:
            raise ValueError("Velocity must be three finite numbers") from exc
        if len(velocity) != 3 or not all(math.isfinite(v) for v in velocity):
            raise ValueError("Velocity must be three finite numbers")

        if spawn_shape not in SPAWN_SHAPES:
            raise ValueError(
                f"Unknown spawn shape '{spawn_shape}'. Expected one of {SPAWN_SHAPES}"
            )
        try:
            inner_radius = float(inner_radius)
            outer_radius = float(outer_radius)
            inclination = float(inclination)
        except (TypeError, ValueError) as exc:
            raise ValueError("Spawn geometry must be numeric") from exc
        if not all(
            math.isfinite(v)
            for v in (inner_radius, outer_radius, inclination)
        ):
            raise ValueError("Spawn geometry must be finite")
        if inner_radius < 0 or outer_radius <= inner_radius:
            raise ValueError(
                "Spawn radii must satisfy 0 <= inner radius < outer radius"
            )

        n_existing = int(self.positions.shape[0])
        if n_existing == 0:
            raise RuntimeError("Cannot insert objects without a central body")
        n_total = n_existing + num

        central_idx = self.central_index
        central_pos = self.positions[central_idx : central_idx + 1]
        central_vel = self.velocities[central_idx : central_idx + 1]
        central_mass = self.masses[central_idx : central_idx + 1]

        offsets, normal = _generate_spawn_positions(
            num, spawn_shape, inner_radius, outer_radius, inclination
        )
        new_positions = offsets + central_pos

        new_masses = cp.full(num, mass, dtype=cp.float32)
        new_alive = cp.ones(num, dtype=cp.float32)
        new_radius = math.log1p(mass * 100.0) * 7.5
        new_radii = cp.full(num, new_radius, dtype=cp.float32)

        base_velocity = cp.asarray(velocity, dtype=cp.float32)
        if mode == "Circular Orbit Velocity":
            new_velocities = _circular_orbit_velocities(
                new_positions,
                central_pos,
                central_mass,
                normal,
                self.G,
            ) + central_vel
        elif mode == "Random Velocity":
            new_velocities = cp.empty((num, 3), dtype=cp.float32)
            new_velocities[:] = base_velocity[None, :]
            new_velocities += cp.random.randn(num, 3).astype(cp.float32) * cp.float32(
                0.001
            )
        else:
            new_velocities = cp.empty((num, 3), dtype=cp.float32)
            new_velocities[:] = base_velocity[None, :]

        positions_new = cp.zeros((n_total, 3), dtype=cp.float32)
        velocities_new = cp.zeros((n_total, 3), dtype=cp.float32)
        masses_new = cp.zeros(n_total, dtype=cp.float32)
        radii_new = cp.zeros(n_total, dtype=cp.float32)
        alive_new = cp.zeros(n_total, dtype=cp.float32)
        colors_new = cp.zeros((n_total, 4), dtype=cp.float32)

        positions_new[:n_existing] = self.positions
        velocities_new[:n_existing] = self.velocities
        masses_new[:n_existing] = self.masses
        radii_new[:n_existing] = self.radii
        alive_new[:n_existing] = self.alive
        colors_new[:n_existing] = self.colors

        positions_new[n_existing:] = new_positions
        velocities_new[n_existing:] = new_velocities
        masses_new[n_existing:] = new_masses
        radii_new[n_existing:] = new_radii
        alive_new[n_existing:] = new_alive

        new_colors = cp.random.rand(num, 4).astype(cp.float32)
        new_colors[:, 3] = cp.float32(1.0)
        colors_new[n_existing:] = new_colors

        self.positions = positions_new
        self.velocities = velocities_new
        self.masses = masses_new
        self.radii = radii_new
        self.alive = alive_new
        self.colors = colors_new

        self.alive_count += num
        self.n_alive[0] += num
        self.accelerations = cp.zeros((n_total, 3), dtype=cp.float32)
        self._collision_buffers = None
        self._collision_pinned = None
        self._accel_valid = False
        self._accel_force_key = None

        # Resolve overlaps only for newly inserted bodies.
        threads = 64
        blocks = (num + threads - 1) // threads
        corrector[blocks, threads](self.positions, self.radii, n_existing)
        self.static_version += 1


# ---------------------------------------------------------------------------
# VisPy camera and renderer
# ---------------------------------------------------------------------------
def _create_orbit_camera():
    from vispy.scene.cameras import TurntableCamera

    class OrbitTurntableCamera(TurntableCamera):
        def __init__(
            self,
            *args,
            rotation_sensitivity=1.0,
            zoom_sensitivity=1.0,
            **kwargs,
        ):
            self.rotation_sensitivity = float(rotation_sensitivity)
            self.zoom_sensitivity = float(zoom_sensitivity)
            super().__init__(*args, **kwargs)
            self.zoom_factor = 0.007 * self.zoom_sensitivity

        def _update_rotation(self, event):
            p1 = event.mouse_event.press_event.pos
            p2 = event.mouse_event.pos
            if self._event_value is None:
                self._event_value = self.azimuth, self.elevation
            factor = 0.5 * self.rotation_sensitivity
            self.azimuth = self._event_value[0] - (p2 - p1)[0] * factor
            self.elevation = self._event_value[1] + (p2 - p1)[1] * factor

        def viewbox_mouse_event(self, event):
            if (
                event.type == "mouse_wheel"
                and not event.handled
                and self.interactive
            ):
                s = 1.1 ** (-event.delta[1] * self.zoom_sensitivity)
                self._scale_factor *= s
                if self._distance is not None:
                    self._distance *= s
                self.view_changed()
                return
            super().viewbox_mouse_event(event)

    return OrbitTurntableCamera(fov=85.0, distance=2000.0)


class SimulationRenderer:
    """Connects a Simulation to a VisPy scene with HUD, selection, and trails."""

    def __init__(self, simulation):
        from vispy import scene

        self.sim = simulation

        self.canvas = scene.SceneCanvas(keys="interactive", bgcolor="black")
        self.view = self.canvas.central_widget.add_view()
        self.camera = _create_orbit_camera()
        self.view.camera = self.camera
        self.view.camera.fov = 85
        self.view.camera.distance = 2000

        self.halo_scatter = scene.visuals.Markers(
            parent=self.view.scene, scaling="fixed"
        )
        self.halo_scatter.visible = False
        self.scatter = scene.visuals.Markers(
            parent=self.view.scene, scaling="fixed"
        )
        self.selected_marker = scene.visuals.Markers(
            parent=self.view.scene, scaling="fixed"
        )
        self.selected_marker.visible = False
        self.trail_line = scene.visuals.Line(
            pos=np.zeros((1, 3), dtype=np.float32),
            color=(0.55, 0.9, 1.0, 0.85),
            width=2.0,
            parent=self.view.scene,
        )
        self.trail_line.visible = False
        self.velocity_lines = scene.visuals.Line(
            pos=np.zeros((2, 3), dtype=np.float32),
            color=(0.5, 0.8, 1.0, 0.55),
            width=1.0,
            connect="segments",
            parent=self.view.scene,
        )
        self.velocity_lines.visible = False

        # Renderer options / controls.
        self.paused = False
        self.time_scale = 1.0
        self._accumulator = 0.0
        self._single_step = False
        self.follow_central = True
        self.show_trails = True
        self.show_velocity_vectors = False
        self.show_glow = True
        self.marker_size_scale = 1.0
        self.selected_index = None
        self.on_selection_changed = None
        self.stats_callback = None
        self._trail = deque(maxlen=TRAIL_LENGTH)

        self._size = 0
        self._static_version = None
        self._pinned_pos = None
        self._pinned_vel = None
        self.host_pos_arr = None
        self.host_vel_arr = None
        self.host_color_arr = None
        self.host_radii_arr = None
        self.host_mass_arr = None
        self.host_alive_arr = None
        self._active_indices = np.array([], dtype=np.int64)
        self._massive_indices = np.array([], dtype=np.int64)
        self._all_alive = True

        self._press_pos = None
        self._last_update_time = None
        self._last_stats_time = 0.0
        self._fps_ema = 0.0
        self.last_stats = {}

        self.canvas.events.mouse_press.connect(self._on_mouse_press)
        self.canvas.events.mouse_release.connect(self._on_mouse_release)

        self._allocate_host_buffers()

    # -- host buffers / static state ---------------------------------------
    def _allocate_host_buffers(self):
        n = int(self.sim.positions.shape[0])
        self._pinned_pos = pinned_memory.alloc_pinned_memory(
            self.sim.positions.nbytes
        )
        self._pinned_vel = pinned_memory.alloc_pinned_memory(
            self.sim.velocities.nbytes
        )
        self.host_pos_arr = np.ndarray(
            self.sim.positions.shape,
            dtype=self.sim.positions.dtype,
            buffer=self._pinned_pos,
        )
        self.host_vel_arr = np.ndarray(
            self.sim.velocities.shape,
            dtype=self.sim.velocities.dtype,
            buffer=self._pinned_vel,
        )
        self.host_color_arr = np.empty((n, 4), dtype=np.float32)
        self.host_radii_arr = np.empty(n, dtype=np.float32)
        self.host_mass_arr = np.empty(n, dtype=np.float32)
        self.host_alive_arr = np.empty(n, dtype=np.float32)
        self.sim.colors.get(out=self.host_color_arr)
        self.sim.radii.get(out=self.host_radii_arr)
        self.sim.masses.get(out=self.host_mass_arr)
        self.sim.alive.get(out=self.host_alive_arr)
        self._size = n
        self._static_version = self.sim.static_version
        self._recompute_masks()
        self._validate_selection_after_resize()

    def _recompute_masks(self):
        alive_mask = self.host_alive_arr > 0.5
        self._active_indices = np.flatnonzero(alive_mask)
        self._all_alive = self._active_indices.size == self._size
        self._massive_indices = np.flatnonzero(
            alive_mask & (self.host_mass_arr >= MASSIVE_MASS_THRESHOLD)
        )

    def _validate_selection_after_resize(self):
        if self.selected_index is not None and not self._is_alive(
            self.selected_index
        ):
            self.select_body(None)

    def _sync_static_data(self):
        n = int(self.sim.positions.shape[0])
        if n != self._size:
            self._allocate_host_buffers()
        elif self.sim.static_version != self._static_version:
            self.sim.colors.get(out=self.host_color_arr)
            self.sim.radii.get(out=self.host_radii_arr)
            self.sim.masses.get(out=self.host_mass_arr)
            self.sim.alive.get(out=self.host_alive_arr)
            self._static_version = self.sim.static_version
            self._recompute_masks()
            self._validate_selection_after_resize()

    def _is_alive(self, index):
        if self.host_alive_arr is None:
            return False
        if not (0 <= index < self.host_alive_arr.shape[0]):
            return False
        return bool(self.host_alive_arr[index] > 0.5)

    # -- selection / picking ------------------------------------------------
    def _on_mouse_press(self, event):
        self._press_pos = np.asarray(event.pos, dtype=float)

    def _on_mouse_release(self, event):
        press_pos = self._press_pos
        self._press_pos = None
        if press_pos is None or getattr(event, "button", 1) != 1:
            return
        if np.linalg.norm(np.asarray(event.pos, dtype=float) - press_pos) > 5.0:
            return
        self.pick_at(event.pos)

    def pick_at(self, canvas_pos):
        if (
            self.host_pos_arr is None
            or self._active_indices.size == 0
        ):
            self.select_body(None)
            return
        try:
            tr = self.scatter.get_transform("visual", "canvas")
            mapped = np.asarray(
                tr.map(self.host_pos_arr[self._active_indices]), dtype=float
            )
        except Exception:
            self.select_body(None)
            return

        if mapped.ndim == 1:
            mapped = mapped.reshape(1, -1)
        if mapped.shape[1] == 4:
            w = mapped[:, 3:4]
            safe_w = np.where(np.abs(w) > 1e-12, w, 1.0)
            xy = mapped[:, :2] / safe_w
        else:
            xy = mapped[:, :2]

        target = np.asarray(canvas_pos, dtype=float)[:2]
        dist_sq = np.sum((xy - target[None, :]) ** 2, axis=1)
        nearest = int(np.argmin(dist_sq))
        if dist_sq[nearest] <= 18.0**2:
            self.select_body(int(self._active_indices[nearest]))
        else:
            self.select_body(None)

    def select_body(self, index):
        if index is not None:
            try:
                index = int(index)
            except (TypeError, ValueError):
                index = None
            if index is not None and not self._is_alive(index):
                index = None
        if index == self.selected_index:
            if index is not None and self.show_trails:
                self._update_selection_visuals()
            return

        self.selected_index = index
        self._trail.clear()
        if index is not None:
            self._trail.append(self.host_pos_arr[index].copy())
        self._update_selection_visuals()
        if self.on_selection_changed is not None:
            self.on_selection_changed(index)

    def clear_selection(self):
        self.select_body(None)

    def _pixels_per_world(self):
        """Approximate screen pixels per world unit at the camera center."""
        try:
            center = np.asarray(self.view.camera.center, dtype=float)
            probe = 100.0
            pts = np.array(
                [
                    center,
                    center + np.array([probe, 0.0, 0.0]),
                    center + np.array([0.0, probe, 0.0]),
                ],
                dtype=float,
            )
            tr = self.scatter.get_transform("visual", "canvas")
            mapped = np.asarray(tr.map(pts), dtype=float)
            if mapped.shape[1] == 4:
                w = mapped[:, 3:4]
                safe_w = np.where(np.abs(w) > 1e-12, w, 1.0)
                xy = mapped[:, :2] / safe_w
            else:
                xy = mapped[:, :2]
            sx = np.linalg.norm(xy[1] - xy[0]) / probe
            sy = np.linalg.norm(xy[2] - xy[0]) / probe
            value = 0.5 * (sx + sy)
            if math.isfinite(value) and value > 1e-12:
                return float(value)
        except Exception:
            pass

        # Fallback camera estimate if the scene transform is not ready yet.
        try:
            h = max(1.0, float(self.canvas.size[1]))
            distance = float(self.view.camera.distance or 2000.0)
            fov = max(0.01, float(self.view.camera.fov or 45.0))
            value = h / (
                2.0 * max(distance, 1e-6)
                * math.tan(math.radians(fov) / 2.0)
            )
            if math.isfinite(value) and value > 1e-12:
                return float(value)
        except Exception:
            pass
        return 1.0

    def _compute_body_pixel_sizes(self):
        """Convert world-space radii to screen pixels with an adaptive floor.

        Large bodies that already project to more than MIN_BODY_PIXELS keep
        their projected size. Smaller bodies are lifted to the minimum, so as
        the camera zooms out the smallest masses receive the largest relative
        boost and the largest masses receive the least.
        """
        if self.host_radii_arr is None:
            return np.array([], dtype=np.float32)
        pixels_per_world = self._pixels_per_world()
        physical_px = (
            self.host_radii_arr.astype(np.float64)
            * float(self.marker_size_scale)
            * pixels_per_world
        )
        sizes = np.maximum(physical_px, MIN_BODY_PIXELS)
        return sizes.astype(np.float32)

    def _update_selection_visuals(self, pixel_sizes=None):
        index = self.selected_index
        if index is None or not self._is_alive(index):
            self.selected_marker.visible = False
            self.trail_line.visible = False
            return

        if pixel_sizes is None:
            pixel_sizes = self._compute_body_pixel_sizes()
        pos = self.host_pos_arr[index].reshape(1, 3)
        size = max(float(pixel_sizes[index]) * 2.5, 12.0)
        self.selected_marker.set_data(
            pos,
            edge_color=None,
            face_color=(1.0, 1.0, 1.0, 0.95),
            size=np.array([size], dtype=np.float32),
            symbol="o",
        )
        self.selected_marker.visible = True

        if self.show_trails and len(self._trail) >= 2:
            self.trail_line.set_data(pos=np.asarray(self._trail, dtype=np.float32))
            self.trail_line.visible = True
        else:
            self.trail_line.visible = False

    # -- camera controls ----------------------------------------------------
    def focus_central(self):
        if self.host_pos_arr is None:
            return
        self.view.camera.center = tuple(
            self.host_pos_arr[self.sim.central_index]
        )

    def focus_selected(self):
        if self.selected_index is None or not self._is_alive(
            self.selected_index
        ):
            return False
        self.view.camera.center = tuple(
            self.host_pos_arr[self.selected_index]
        )
        return True

    def reset_camera(self):
        self.view.camera.elevation = 30.0
        self.view.camera.azimuth = 30.0
        self.view.camera.roll = 0.0
        self.view.camera.fov = 85.0
        self.view.camera.distance = 2000.0
        self.focus_central()

    def set_rotation_sensitivity(self, value):
        self.camera.rotation_sensitivity = float(value)

    def set_zoom_sensitivity(self, value):
        self.camera.zoom_sensitivity = float(value)
        self.camera.zoom_factor = 0.007 * self.camera.zoom_sensitivity

    def set_time_scale(self, value):
        self.time_scale = max(0.0, float(value))

    def single_step(self):
        self._single_step = True

    def on_simulation_reset(self):
        self._accumulator = 0.0
        self._single_step = False
        self.select_body(None)
        self._sync_static_data()

    # -- rendering ----------------------------------------------------------
    def _update_halo(self, pixel_sizes):
        if not self.show_glow or self._massive_indices.size == 0:
            self.halo_scatter.visible = False
            return
        idx = self._massive_indices
        colors = self.host_color_arr[idx].copy()
        colors[:, 3] = np.float32(0.16)
        sizes = np.maximum(pixel_sizes[idx] * np.float32(2.8), 8.0)
        self.halo_scatter.set_data(
            self.host_pos_arr[idx],
            edge_color=None,
            face_color=colors,
            size=sizes,
            symbol="o",
        )
        self.halo_scatter.visible = True

    def _update_velocity_vectors(self):
        if not self.show_velocity_vectors or self._active_indices.size == 0:
            self.velocity_lines.visible = False
            return
        idx = self._active_indices
        pos = self.host_pos_arr[idx]
        vel = self.host_vel_arr[idx]
        speeds = np.linalg.norm(vel, axis=1)
        finite = np.isfinite(speeds) & (speeds > 0)
        if not np.any(finite):
            self.velocity_lines.visible = False
            return
        ref_speed = float(np.percentile(speeds[finite], 90))
        if ref_speed <= 0 or not np.isfinite(ref_speed):
            self.velocity_lines.visible = False
            return
        scale = 800.0 / ref_speed
        ends = (pos + vel * np.float32(scale)).astype(np.float32)
        segments = np.empty((2 * pos.shape[0], 3), dtype=np.float32)
        segments[0::2] = pos
        segments[1::2] = ends
        self.velocity_lines.set_data(pos=segments)
        self.velocity_lines.visible = True

    def update(self, event=None):
        t_start = time.perf_counter()
        self._sync_static_data()

        steps = 0
        if self._single_step:
            steps = 1
            self._single_step = False
        elif not self.paused:
            self._accumulator += self.time_scale
            steps = int(self._accumulator)
            if steps > MAX_SUBSTEPS:
                steps = MAX_SUBSTEPS
                self._accumulator = 0.0
            else:
                self._accumulator -= steps

        t_compute_start = time.perf_counter()
        if steps > 0:
            for _ in range(steps):
                self.sim.step()
            self.sim.compute_stream.synchronize()
        else:
            # Ensure pending uploads from insertion/reset are complete even
            # when physics is paused. This is a cheap no-op when idle.
            cp.cuda.Device().synchronize()
        t_compute_end = time.perf_counter()

        with self.sim.transfer_stream:
            self.sim.positions.get(
                out=self.host_pos_arr, stream=self.sim.transfer_stream
            )
            if self.show_velocity_vectors:
                self.sim.velocities.get(
                    out=self.host_vel_arr, stream=self.sim.transfer_stream
                )
        self.sim.transfer_stream.synchronize()
        t_transfer_end = time.perf_counter()

        # Collisions may have changed alive/radii/colors during the step.
        if self.sim.static_version != self._static_version:
            self._sync_static_data()

        pixel_sizes = self._compute_body_pixel_sizes()
        if self._all_alive:
            pos_data = self.host_pos_arr
            color_data = self.host_color_arr
            size_data = pixel_sizes
        else:
            idx = self._active_indices
            pos_data = self.host_pos_arr[idx]
            color_data = self.host_color_arr[idx]
            size_data = pixel_sizes[idx]

        self.scatter.set_data(
            pos_data,
            edge_color=None,
            face_color=color_data,
            size=size_data,
            symbol="o",
        )
        self._update_halo(pixel_sizes)
        self._update_velocity_vectors()

        if self.selected_index is not None:
            if not self._is_alive(self.selected_index):
                self.select_body(None)
            else:
                if steps > 0:
                    self._trail.append(
                        self.host_pos_arr[self.selected_index].copy()
                    )
                self._update_selection_visuals(pixel_sizes)

        if self.follow_central and self.host_pos_arr is not None:
            self.view.camera.center = tuple(
                self.host_pos_arr[self.sim.central_index]
            )
        self.canvas.update()
        t_render_end = time.perf_counter()

        now = t_render_end
        if self._last_update_time is not None:
            dt_frame = now - self._last_update_time
            if dt_frame > 0:
                instant_fps = 1.0 / dt_frame
                if self._fps_ema <= 0:
                    self._fps_ema = instant_fps
                else:
                    self._fps_ema = 0.9 * self._fps_ema + 0.1 * instant_fps
        self._last_update_time = now

        self.last_stats = {
            "fps": self._fps_ema,
            "physics_ms": (t_compute_end - t_compute_start) * 1000.0,
            "transfer_ms": (t_transfer_end - t_compute_end) * 1000.0,
            "render_ms": (t_render_end - t_transfer_end) * 1000.0,
            "steps": steps,
            "bodies": int(self.sim.positions.shape[0]),
            "alive": int(self.sim.alive_count),
            "merges": int(self.sim.merge_count),
        }
        if (
            self.stats_callback is not None
            and now - self._last_stats_time >= 0.2
        ):
            self._last_stats_time = now
            self.stats_callback(self.last_stats)


def main():
    from vispy import app

    app.use_app("pyqt6")
    sim = Simulation()
    renderer = SimulationRenderer(sim)
    timer = app.Timer(interval=0.016, connect=renderer.update, start=True)
    renderer.canvas.show()
    app.run()
    del timer


if __name__ == "__main__":
    main()
