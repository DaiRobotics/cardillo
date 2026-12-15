from cardillo.system import System
from cardillo.discrete import Frame
from cardillo.constraints import RigidConnection
from cardillo.rods.force_line_distributed import RodGravity

from cardillo.rods import (
    CircularCrossSection,
    CrossSectionInertias,
    Simo1986,
    RodTendonForce,
    RodTendonKinematics,
    DiscreteRod,
)
from cardillo.utility.coo_matrix import CooMatrix
from cardillo.math import Exp_SO3_quat
from cardillo.discrete import RigidBody
from cardillo.forces import Force

import numpy as np


class ControllerFeedbackLinearization:
    def __init__(
        self,
        rod,
        tendons: list[RodTendonKinematics],
        Kd=0.0,
        Kp=0.0,
        name="controller",
    ) -> None:
        self.rod = rod
        self.tendons = tendons
        self.name = name
        self.nla_tau = len(tendons)
        self.ntau = 3 * 3

        self.Kd = Kd
        self.Kp = Kp
        self.dla_t_dbeta = np.zeros((self.nla_tau, 3))
        self.la_t_comp = np.zeros(self.nla_tau, dtype=np.float64)

    def W_tau(self, t, q):
        W_tau = CooMatrix((self._nu, self.nla_tau))
        for i, td, qDOF, uDOF in zip(
            range(self.nla_tau), self.tendons, self._td_qDOF, self._td_uDOF
        ):
            W_tau[i, uDOF, i] = td.W_t(q[qDOF])
        return W_tau

    def Wla_tau_q(self, t, q, u):
        coo = CooMatrix((self._nu, self._nq))
        for i, td, la_tau, qDOF, uDOF in zip(
            range(self.nla_tau),
            self.tendons,
            self.la_tau(t, q, u),
            self._td_qDOF,
            self._td_uDOF,
        ):
            q_td = q[qDOF]
            W_t_q = td.W_t_q(q_td)
            coo[2 * i, uDOF, qDOF] = W_t_q * la_tau
            coo[2 * i + 1, uDOF, -7:-4] = (
                td.W_t(q[qDOF])[:, None] @ self.dla_t_dbeta[None, i] * (-self.Kp)
            )
        return coo

    def Wla_tau_u(self, t, q, u):
        coo = CooMatrix((self._nu, self._nu))
        for i, td, qDOF, uDOF in zip(
            range(self.nla_tau),
            self.tendons,
            self._td_qDOF,
            self._td_uDOF,
        ):
            coo[i, uDOF, -6:-3] = (
                td.W_t(q[qDOF])[:, None] @ self.dla_t_dbeta[None, i] * (-self.Kd)
            )
        return coo

    def tau(self, t):
        return np.zeros(self.ntau, dtype=np.float64)

    def la_tau(self, t, q, u):
        ref_traj = self.tau(t)
        r_OP = q[-7:-4]
        v_P = u[-6:-3]
        r_OP_des, v_P_des, a_P_des = ref_traj[:3], ref_traj[3:6], ref_traj[6:9]
        beta = a_P_des + self.Kd * (v_P_des - v_P) + self.Kp * (r_OP_des - r_OP)
        return self.la_t_comp + self.dla_t_dbeta @ beta

    def assembler_callback(self):
        qDOF = self.rod.qDOF
        uDOF = self.rod.uDOF

        self._td_qDOF = []
        self._td_uDOF = []
        for td in self.tendons:
            assert min(qDOF) <= min(td.qDOF) and max(qDOF) >= max(td.qDOF)
            self._td_qDOF.append(np.searchsorted(qDOF, td.qDOF))
            assert min(uDOF) <= min(td.uDOF) and max(uDOF) >= max(td.uDOF)
            self._td_uDOF.append(np.searchsorted(uDOF, td.uDOF))

        self.qDOF = qDOF
        self.uDOF = uDOF
        self._nq = len(self.qDOF)
        self._nu = len(self.uDOF)


class ControllerInverseStatics:
    def __init__(
        self,
        rod,
        tendons: list[RodTendonKinematics],
        Kp=0.0,
        name="controller",
    ) -> None:
        self.rod = rod
        self.tendons = tendons
        self.name = name
        self.nu = self.nla_tau = len(tendons)
        # self.ntau = 3 * 2
        self.u0 = np.zeros(self.nu, dtype=np.float64)

        self.Kp = Kp
        self.dr_OP_dla_t_inv = np.zeros((self.nla_tau, 3))

    def M(self, t, q):
        coo = CooMatrix((self._nu, self._nu))
        coo[-self.nu :, -self.nu :] = np.eye(self.nu, dtype=np.float64) * 100
        return coo

    # def q_dot(self, t, q, u):
    #     r_OP = q[-7 - self.nla_tau : -4 - self.nla_tau]
    #     tau = self.tau(t)
    #     r_OP_des, v_P_des = tau[:3], tau[3:6]
    #     return self.dr_OP_dla_t_inv @ (v_P_des + (r_OP_des - r_OP) * self.Kp)

    # def q_dot_q(self, t, q, u):
    #     coo = CooMatrix((self.nq, self._nq))
    #     coo[:, -self.nla_tau - 7 : -self.nla_tau - 4] = self.dr_OP_dla_t_inv * (
    #         -self.Kp
    #     )
    #     return coo

    # def W_tau(self, t, q):
    #     W_tau = CooMatrix((self._nu, self.nla_tau))
    #     for i, td, qDOF, uDOF in zip(
    #         range(self.nla_tau), self.tendons, self._td_qDOF, self._td_uDOF
    #     ):
    #         W_tau[i, uDOF, i] = td.W_t(q[qDOF])
    #     return W_tau

    # def Wla_tau_q(self, t, q, u, tau):
    #     coo = CooMatrix((self._nu, self._nq))
    #     for i, td, la_tau, qDOF, uDOF in zip(
    #         range(self.nla_tau),
    #         self.tendons,
    #         self.la_tau(t, q, u, tau),
    #         self._td_qDOF,
    #         self._td_uDOF,
    #     ):
    #         q_td = q[qDOF]
    #         W_t_q = td.W_t_q(q_td)
    #         coo[2 * i, uDOF, qDOF] = W_t_q * la_tau
    #         coo[2 * i + 1, uDOF, -self.nla_tau + i] = td.W_t(q[qDOF])
    #     return coo

    # def tau(self, t):
    #     return np.zeros(self.ntau, dtype=np.float64)

    # def la_tau(self, t, q, u, tau):
    #     return q[-self.nla_tau :]

    def assembler_callback(self):
        qDOF = self.rod.qDOF
        uDOF = self.rod.uDOF

        self._td_qDOF = []
        self._td_uDOF = []
        for td in self.tendons:
            assert min(qDOF) <= min(td.qDOF) and max(qDOF) >= max(td.qDOF)
            self._td_qDOF.append(np.searchsorted(qDOF, td.qDOF))
            assert min(uDOF) <= min(td.uDOF) and max(uDOF) >= max(td.uDOF)
            self._td_uDOF.append(np.searchsorted(uDOF, td.uDOF))

        self.qDOF = qDOF
        self.uDOF = np.concatenate([uDOF, self.my_uDOF])
        self._nq = len(self.qDOF)
        self._nu = len(self.uDOF)


def gen_tdcr_dai2026(
    rod_nelement=10, rod_q0=None, g_accel=9.81, damping_ratio=0, statics=True
):
    # ---- pysical parameters ----
    h_foot = 11.5e-3
    r_hole = 65e-3
    platform_m = 0.185  # [kg] mass of platform
    platform_h = 14.5e-3  # [m] height of platform
    platform_r = 75e-3  # [m] radius of platform
    rod_l0 = 95e-3  # [m] length of rod
    rod_r = 30e-3  # [m] radius of rod
    rod_m = 0.433  # [kg] mass of rod
    rod_density = rod_m / (np.pi * rod_l0 * rod_r**2)  # [kg/m^3] density of material
    rod_r_OC0 = np.array([0, 0, h_foot], dtype=np.float64)
    rod_A_IB0 = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)
    E, G = 2.563e5, 8.543e4
    g_accel = 9.81

    # ---- rod ----
    radius = lambda xi: rod_r
    cross_section = CircularCrossSection(radius)
    EA = lambda xi: E * cross_section.area(xi)
    EI = lambda xi: E * cross_section.second_moment(xi)[1, 1]
    GA = lambda xi: G * cross_section.area(xi)
    GJ = lambda xi: G * cross_section.second_moment(xi)[0, 0]
    material_model = Simo1986(
        lambda xi: np.array([EA(xi), GA(xi), GA(xi)]),
        lambda xi: np.array([GJ(xi), EI(xi), EI(xi)]),
    )

    # ---- system ----
    system = System()

    # ---- inital configuration ----
    rod_l = rod_l0 / (1 - (platform_m + rod_m) * g_accel / EA(0))
    if rod_q0 is None:

        def r_OP(xi):
            return np.array([xi * rod_l, 0, 0], dtype=np.float64)

        A_IB = lambda xi: np.eye(3, dtype=np.float64)
        q0 = DiscreteRod.pose_configuration(
            rod_nelement,
            r_OP,
            A_IB,
            r_OC0=rod_r_OC0,
            A_IB0=rod_A_IB0,
        )
    else:
        q0 = rod_q0.copy()
    Q = q0.copy()

    rod = DiscreteRod(
        cross_section,
        material_model,
        rod_nelement,
        Q=Q,
        q0=q0,
        cross_section_inertias=CrossSectionInertias(rod_density, cross_section),
        damping_ratio=damping_ratio,
    )

    # ---- pltatform ----
    B_Theta_C = np.diag(
        [1 / 12 * platform_m * (3 * platform_r**2 + platform_h**2)] * 2
        + [1 / 2 * platform_m * platform_r**2]
    )
    platform = RigidBody(
        mass=platform_m,
        B_Theta_C=B_Theta_C,
        q0=np.array(
            [0, 0, rod_l + platform_h / 2 + h_foot, 1, 0, 0, 0], dtype=np.float64
        ),
        u0=np.zeros(6, dtype=np.float64),
    )

    # ---- rigid connections ----
    rc = RigidConnection(rod, system.origin, xi1=0)
    rc2 = RigidConnection(rod, platform, xi1=1)

    # ---- external forces ----
    platform_gravity = Force(
        np.array([0, 0, -platform_m * g_accel], dtype=np.float64), platform
    )
    if statics:

        rod_gravity = RodGravity(
            rod,
            rod_density,
            g_accel=g_accel,
            g_direction=np.array([0, 0, -1]),
        )
    else:
        rod_gravity = RodGravity(
            rod,
            rod_density,
            g_accel=g_accel,
            g_direction=np.array([0, 0, -1]),
        )

    # ---- tendons ----
    n_tendons = 4
    tendons = []
    B_r_CP_lists = [
        [
            np.array(
                [
                    -h_foot * (xi == 0),
                    r_hole * np.sin(phi),
                    -r_hole * np.cos(phi),
                ]
            )
            for xi in np.linspace(0, 1, 2)
        ]
        for phi in np.linspace(0, 2 * np.pi, n_tendons, endpoint=False)
    ]
    for B_r_CP_list in B_r_CP_lists:
        n_vert = len(B_r_CP_list)
        tendon = RodTendonForce(
            rod,
            xis=[i / (n_vert - 1) for i in range(n_vert)],
            B_r_CPs=B_r_CP_list,
        )
        tendons.append(tendon)

    # --- assemble system ---
    system.add(rod, platform, rc, rc2)
    system.add(*tendons)
    system.add(rod_gravity)
    system.add(platform_gravity)
    system.assemble()

    return {
        "system": system,
        "tendons": tendons,
        "rod": rod,
        "rod_gravity": rod_gravity,
    }
