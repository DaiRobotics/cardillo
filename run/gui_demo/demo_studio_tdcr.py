"""Hand-written TDCR model, wrapped in `build(...)` for the studio.

    python run/gui_demo/studio.py run/gui_demo/demo_studio_tdcr.py
or
    python run/gui_demo/demo_studio_tdcr.py

Everything inside build() is ordinary hand-written cardillo code; only the
keyword arguments are exposed as GUI parameters.
"""

import numpy as np

from cardillo.utility.jax_cache_config import configure_cache

configure_cache("gui_demo_studio_tdcr")

from cardillo.system import System
from cardillo.constraints import RigidConnection
from cardillo.rods import (
    CircularCrossSection,
    CrossSectionInertias,
    Simo1986,
    RodTendonForce,
    DiscreteRod,
)
from cardillo.rods.force_line_distributed import RodGravity


def build(
    rod_nelement=12,
    rod_length=0.192,
    r_base=14e-3,
    r_tip=8.5e-3,
    E=2.563e5,
    G=8.543e4,
    density=1.41e3,
    g_accel=9.81,
    n_tendons=4,
):
    # ---- rod ----
    radius = lambda xi: r_base * (1 - xi) + r_tip * xi
    cross_section = CircularCrossSection(radius)
    material_model = Simo1986(
        lambda xi: np.array(
            [
                E * cross_section.area(xi),
                G * cross_section.area(xi),
                G * cross_section.area(xi),
            ]
        ),
        lambda xi: np.array(
            [
                G * cross_section.second_moment(xi)[0, 0],
                E * cross_section.second_moment(xi)[1, 1],
                E * cross_section.second_moment(xi)[1, 1],
            ]
        ),
    )
    q0 = DiscreteRod.pose_configuration(
        rod_nelement,
        lambda xi: np.array([xi * rod_length, 0, 0], dtype=float),
        lambda xi: np.eye(3),
        # pass numpy arrays explicitly: the jnp defaults break the numba Log_SO3_quat
        r_OC0=np.zeros(3),
        A_IB0=np.eye(3),
    )
    rod = DiscreteRod(
        cross_section,
        material_model,
        rod_nelement,
        Q=q0.copy(),
        q0=q0,
        cross_section_inertias=CrossSectionInertias(density, cross_section),
        name="rod",
    )

    system = System()
    rc = RigidConnection(rod, system.origin, xi1=0)
    rc.name = "clamping"

    # ---- tendons, routed along the surface ----
    tendons = []
    for k, phi in enumerate(np.linspace(0, 2 * np.pi, n_tendons, endpoint=False)):
        xis = np.linspace(0, 1, 13)
        B_r_CPs = [
            np.array([0, radius(xi) * np.sin(phi), -radius(xi) * np.cos(phi)])
            for xi in xis
        ]
        td = RodTendonForce(rod, xis=list(xis), B_r_CPs=B_r_CPs)
        td.name = f"tendon{k + 1}"
        tendons.append(td)

    # ---- gravity (its tau is a load factor) ----
    gravity = RodGravity(
        rod, density, g_accel=g_accel, g_direction=np.array([0, 0, -1])
    )
    gravity.name = "gravity"

    system.add(rod, rc)
    system.add(*tendons)
    system.add(gravity)
    system.assemble()

    # default inputs: pull tendon 1 with 1 N, ramp gravity to full
    tau_end = np.zeros(system.ntau)
    tau_end[tendons[0].tauDOF] = 1.0
    tau_end[gravity.tauDOF] = 1.0
    system.set_tau(lambda t, tau_end=tau_end: t * tau_end)

    return {
        "system": system,
        "rod": rod,
        "tendons": tendons,
        "scene_setup": lambda scene: scene.add_ground(
            -0.05, 0.25, -0.15, 0.15, z0=-0.15
        ),
    }


if __name__ == "__main__":
    from studio import studio

    studio(build)
