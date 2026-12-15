from abc import ABC
import numpy as np
from numpy.lib.stride_tricks import as_strided

from vtk import (
    VTK_BEZIER_WEDGE,
    vtkUnstructuredGrid,
    vtkPoints,
    vtkDataSetSurfaceFilter,
    vtkDataSetMapper,
    vtkActor,
)
from vtk.util.numpy_support import numpy_to_vtk

from jax import vmap, jit, jacrev
from jax import numpy as jnp

from cardillo.contributions import CContribution, HContribution
from cardillo.math_numba import (
    norm,
    cross3,
    Log_SO3_quat,
)
from cardillo import math_jax as mj
from cardillo.math import A_IB_basic
from cardillo.utility.coo_matrix import CooMatrix
from cardillo.utility.check_time_derivatives import check_time_derivatives
from cardillo.visualization.vtk_render2 import RuntimeVisualBase

from ._cross_section import CrossSectionInertias, CircularCrossSection


XI_TOL = ALP_TOL = 1e-10

E3 = jnp.eye(3, dtype=jnp.float64)
Z3 = jnp.zeros((3, 3))
Z34 = jnp.zeros((3, 4))


def _slice_to_array(s):
    if isinstance(s, slice):
        return np.arange(*s.indices(s.stop))
    elif isinstance(s, list):
        return [_slice_to_array(el) for el in s]


def _combine_indices(rows_list, cols_list):
    # rows_list and cols_list are lists of slices or arrays that define the submatrices of the COO matrix.
    ptr = np.empty(len(rows_list) + 1, dtype=int)
    ptr[0] = 0
    # count number
    for i, (rows, cols) in enumerate(zip(rows_list, cols_list)):
        if isinstance(rows, slice):
            start, stop, step = rows.indices(rows.stop)
            nrow = (stop - start) // step
        else:
            nrow = len(rows)
        if isinstance(cols, slice):
            start, stop, step = cols.indices(cols.stop)
            ncol = (stop - start) // step
        else:
            ncol = len(cols)
        ptr[i + 1] = ptr[i] + nrow * ncol
    rows_combined = np.empty(ptr[-1], dtype=int)
    cols_combined = np.empty(ptr[-1], dtype=int)
    # set rows and cols
    for i, (rows, cols) in enumerate(zip(rows_list, cols_list)):
        if isinstance(rows, slice):
            rows = _slice_to_array(rows)
        if isinstance(cols, slice):
            cols = _slice_to_array(cols)
        rows_combined[ptr[i] : ptr[i + 1]] = rows.repeat(len(cols))
        cols_combined[ptr[i] : ptr[i + 1]] = np.tile(cols, len(rows))
    return ptr, rows_combined, cols_combined


class NodeKinematics(ABC):

    @staticmethod
    @jit
    def r_OP(q, B_r_CP):
        r_OC = q[:3]
        A_IB = NodeKinematics.A_IB(q)
        return r_OC + A_IB @ B_r_CP

    @staticmethod
    @jit
    def r_OP_q(q, B_r_CP):
        A_IB_q = NodeKinematics.A_IB_q(q)
        r_OC_q = jnp.concatenate([E3, Z34], axis=1)
        return r_OC_q + B_r_CP @ A_IB_q

    @staticmethod
    @jit
    def v_P(q, u, B_r_CP):
        A_IB = NodeKinematics.A_IB(q)
        B_Omega = NodeKinematics.B_Omega(u)
        v_C = u[:3]
        return v_C + A_IB @ mj.cross3(B_Omega, B_r_CP)

    @staticmethod
    @jit
    def v_P_q(q, u, B_r_CP):
        A_IB_q = NodeKinematics.A_IB_q(q)
        B_Omega = NodeKinematics.B_Omega(u)
        return mj.cross3(B_Omega, B_r_CP) @ A_IB_q

    @staticmethod
    @jit
    def J_P(q, B_r_CP):
        A_IB = NodeKinematics.A_IB(q)
        B_r_CP_tilde = mj.ax2skew(B_r_CP)
        r_CP_tilde = A_IB @ B_r_CP_tilde

        return jnp.concatenate([E3, -r_CP_tilde], axis=1)

    @staticmethod
    @jit
    def J_P_q(q, B_r_CP):
        A_IB_q = NodeKinematics.A_IB_q(q)
        B_r_CP_tilde = mj.ax2skew(B_r_CP)
        r_CP_tilde_q = B_r_CP_tilde.T @ A_IB_q

        Z = jnp.zeros((3, 3, 7))
        J_P_q = jnp.concatenate([Z, -r_CP_tilde_q], axis=1)  # (3,6,7)
        return J_P_q

    @staticmethod
    @jit
    def a_P(q, u, u_dot, B_r_CP):
        A_IB = NodeKinematics.A_IB(q)
        B_Omega = NodeKinematics.B_Omega(u)
        B_Psi = NodeKinematics.B_Psi(u_dot)
        a_C = u_dot[:3]
        return a_C + A_IB @ (
            mj.cross3(B_Psi, B_r_CP) + mj.cross3(B_Omega, mj.cross3(B_Omega, B_r_CP))
        )

    @staticmethod
    @jit
    def A_IB(q):
        return mj.Exp_SO3_quat(q[3:])

    @staticmethod
    @jit
    def A_IB_q(q):
        p = q[3:7]
        A_P = mj.Exp_SO3_quat_P(p)

        A_IB_q = jnp.concatenate([jnp.zeros((3, 3, 3)), A_P], axis=-1)  # (3,3,7)

        return A_IB_q

    @staticmethod
    @jit
    def B_Omega(u):
        return u[3:6]

    @staticmethod
    @jit
    def B_Psi(u_dot):
        """Since we use Petrov-Galerkin method we only interpolate the nodal
        time derivative of the angular velocities in the B-frame.
        """
        return u_dot[3:6]

    r_OP_batch = jit(vmap(r_OP.__func__))
    r_OP_q_batch = jit(vmap(r_OP_q.__func__))
    J_P_batch = jit(vmap(J_P.__func__))
    J_P_q_batch = jit(vmap(J_P_q.__func__))

    B_J_R = jnp.array([[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]])
    B_Omega_q = jnp.zeros((3, 7))
    B_J_R_q = jnp.zeros((3, 6, 7))
    B_Psi_q = jnp.zeros((3, 7))
    B_Psi_u = jnp.zeros((3, 6))


class ElementKinematics(ABC):

    @staticmethod
    @jit
    def r_OP(alpha, q, B_r_CP):
        A_IB = ElementKinematics.A_IB(alpha, q)
        r_OC0, r_OC1 = q[:3], q[7:10]
        r_OC = r_OC0 + alpha * (r_OC1 - r_OC0)
        return r_OC + A_IB @ B_r_CP

    @staticmethod
    @jit
    def r_OP_q(alpha, q, B_r_CP):
        A_IB_q = ElementKinematics.A_IB_q(alpha, q)
        r_OC_q = jnp.concatenate(
            [
                (1.0 - alpha) * E3,  # cols 0:3
                Z34,  # cols 3:7
                alpha * E3,  # cols 7:10
                Z34,  # cols 10:14
            ],
            axis=1,
        )
        return r_OC_q + B_r_CP @ A_IB_q

    @staticmethod
    @jit
    def v_P(alpha, q, u, B_r_CP):
        A_IB = ElementKinematics.A_IB(alpha, q)
        B_Omega = ElementKinematics.B_Omega(alpha, u)
        v_C0 = u[:3]
        v_C1 = u[6:9]
        v_C = v_C0 + alpha * (v_C1 - v_C0)
        return v_C + A_IB @ mj.cross3(B_Omega, B_r_CP)

    @staticmethod
    @jit
    def v_P_q(alpha, q, u, B_r_CP):
        A_IB_q = ElementKinematics.A_IB_q(alpha, q)
        B_Omega = ElementKinematics.B_Omega(alpha, u)
        return mj.cross3(B_Omega, B_r_CP) @ A_IB_q

    @staticmethod
    @jit
    def J_P(alpha, q, B_r_CP):
        A_IB = ElementKinematics.A_IB(alpha, q)
        B_r_CP_tilde = mj.ax2skew(B_r_CP)
        r_CP_tilde = A_IB @ B_r_CP_tilde

        return jnp.concatenate(
            [
                (1.0 - alpha) * E3,
                -(1.0 - alpha) * r_CP_tilde,
                alpha * E3,
                -alpha * r_CP_tilde,
            ],
            axis=1,
        )

    @staticmethod
    @jit
    def J_P_q(alpha, q, B_r_CP):
        A_IB_q = ElementKinematics.A_IB_q(alpha, q)
        B_r_CP_tilde = mj.ax2skew(B_r_CP)
        r_CP_tilde_q = B_r_CP_tilde.T @ A_IB_q

        J_P_q = jnp.concatenate(
            [
                jnp.zeros((3, 3, 14)),
                -(1.0 - alpha) * r_CP_tilde_q,
                jnp.zeros((3, 3, 14)),
                -alpha * r_CP_tilde_q,
            ],
            axis=1,
        )
        return J_P_q

    @staticmethod
    @jit
    def a_P(alpha, q, u, u_dot, B_r_CP):
        A_IB = ElementKinematics.A_IB(alpha, q)
        B_Omega = ElementKinematics.B_Omega(alpha, u)
        B_Psi = ElementKinematics.B_Psi(alpha, u_dot)
        a_C0 = u_dot[:3]
        a_C1 = u_dot[6:9]
        a_C = a_C0 + alpha * (a_C1 - a_C0)
        return a_C + A_IB @ (
            mj.cross3(B_Psi, B_r_CP) + mj.cross3(B_Omega, mj.cross3(B_Omega, B_r_CP))
        )

    @staticmethod
    @jit
    def A_IB(alpha, q):
        P0, P1 = q[3:7], q[10:]
        P = P0 + alpha * (P1 - P0)
        return mj.Exp_SO3_quat(P)

    @staticmethod
    @jit
    def A_IB_q(alpha, q):
        P0, P1 = q[3:7], q[10:]
        P = P0 + alpha * (P1 - P0)

        A_P = mj.Exp_SO3_quat_P(P)

        A_IB_q = jnp.concatenate(
            [
                jnp.zeros((3, 3, 3)),
                (1.0 - alpha) * A_P,
                jnp.zeros((3, 3, 3)),
                alpha * A_P,
            ],
            axis=-1,
        )  # (3,3,14)

        return A_IB_q

    @staticmethod
    @jit
    def B_Omega(alpha, u):
        B_Omega_1 = u[3:6]
        B_Omega_2 = u[9:12]
        return B_Omega_1 + alpha * (B_Omega_2 - B_Omega_1)

    @staticmethod
    @jit
    def B_Psi(alpha, u_dot):
        """Since we use Petrov-Galerkin method we only interpolate the nodal
        time derivative of the angular velocities in the B-frame.
        """
        B_Psi_1 = u_dot[3:6]
        B_Psi_2 = u_dot[9:12]
        B_Psi = B_Psi_1 + alpha * (B_Psi_2 - B_Psi_1)
        return B_Psi

    @staticmethod
    @jit
    def B_J_R(alpha):
        return jnp.array(
            [
                [0, 0, 0, 1 - alpha, 0, 0, 0, 0, 0, alpha, 0, 0],
                [0, 0, 0, 0, 1 - alpha, 0, 0, 0, 0, 0, alpha, 0],
                [0, 0, 0, 0, 0, 1 - alpha, 0, 0, 0, 0, 0, alpha],
            ]
        )

    r_OP_batch = jit(vmap(r_OP.__func__))
    r_OP_q_batch = jit(vmap(r_OP_q.__func__))
    J_P_batch = jit(vmap(J_P.__func__))
    J_P_q_batch = jit(vmap(J_P_q.__func__))

    B_Omega_q = jnp.zeros((3, 14))
    B_J_R_q = jnp.zeros((3, 12, 14))
    B_Psi_q = jnp.zeros((3, 14))
    B_Psi_u = jnp.zeros((3, 12))


class DiscreteRodExport(RuntimeVisualBase):
    def __init__(
        self,
        nelement,
        xi_node,
        cross_section,
        subdivision=4,
        color=(82, 108, 164),
        opacity=1,
    ):
        self._color = color
        self._opacity = opacity
        self._subdivision = subdivision
        self._init_ugrid(nelement, xi_node, cross_section, color)

    def _init_ugrid(self, nelement, xi_node, cross_section, color):
        if isinstance(cross_section, CircularCrossSection):
            weights = [
                1.0,
                1.0,
                1.0,
                0.5,
                0.5,
                0.5,
            ]
            degrees = [2, 2, 1]
            ctype = VTK_BEZIER_WEDGE
        # elif isinstance(rod.cross_section, RectangularCrossSection):
        #     npts = 16
        #     weights = [1] * 16
        #     degrees = [1, 1, 3]
        #     ctype = vtk.VTK_BEZIER_HEXAHEDRON
        else:
            raise NotImplementedError

        self._ugrid = vtkUnstructuredGrid()

        # points
        self._body_points = np.empty((6 * (nelement + 1), 3), dtype=float)
        array = numpy_to_vtk(self._body_points, deep=False)
        vtk_points = vtkPoints()
        vtk_points.SetData(array)
        self._ugrid.SetPoints(vtk_points)

        # cells
        self._ugrid.Allocate(nelement)
        for i in range(nelement):
            self._ugrid.InsertNextCell(
                ctype,
                12,
                list(range(i * 6, i * 6 + 3))
                + list(range((i + 1) * 6, (i + 1) * 6 + 3))
                + list(range(i * 6 + 3, (i + 1) * 6))
                + list(range((i + 1) * 6 + 3, (i + 2) * 6)),
            )

        # point data: RationalWeights
        pdata = self._ugrid.GetPointData()
        array = numpy_to_vtk(np.tile(weights, nelement + 1))
        pdata.SetRationalWeights(array)

        # cell data: HigherOrderDegrees
        cdata = self._ugrid.GetCellData()
        array = numpy_to_vtk(np.repeat([degrees], nelement, axis=0))
        cdata.SetHigherOrderDegrees(array)

        # cell data: Colors
        array = numpy_to_vtk(np.repeat([color], nelement, axis=0))
        array.SetName("Colors")
        cdata.AddArray(array)

        # cell data: Strains
        self._strain = np.zeros((nelement, 6), dtype=float)
        array = numpy_to_vtk(self._strain, deep=False)
        array.SetName("Strains")
        array.SetComponentName(0, "B_gamma_x")
        array.SetComponentName(1, "B_gamma_y")
        array.SetComponentName(2, "B_gamma_z")
        array.SetComponentName(3, "B_kappa_x")
        array.SetComponentName(4, "B_kappa_y")
        array.SetComponentName(5, "B_kappa_z")
        cdata.AddArray(array)

        # control points on circle
        phis = np.linspace(0.0, 2.0 * np.pi, 3, endpoint=False)
        phis2 = phis + (np.pi / 3.0)
        points = []
        for n in range(nelement + 1):
            if cross_section._variable:
                radius = cross_section.radius(
                    xi_node[n]
                )  # Assuming a simple case, adjust as needed
            else:
                radius = cross_section.radius
            # on circle
            xys1 = (
                np.stack([np.zeros_like(phis), np.cos(phis), np.sin(phis)], axis=1)
                * radius
            )
            # out of circle
            xys2 = np.stack(
                [np.zeros_like(phis2), np.cos(phis2), np.sin(phis2)], axis=1
            ) * (2.0 * radius)
            points.append(np.concatenate([xys1, xys2], axis=0).T)
        self._ctrl_pts_bezier_circle = np.array(points)

    def _update_ugrid(self, sol_i, strain=False):
        q_rod = sol_i.q[self.qDOF]
        q_nodes = self._view_nodal_q(q_rod)
        r_OC_nodes = q_nodes[:, :3]
        A_IB_nodes = mj.Exp_SO3_quat_batch(q_nodes[:, 3:]).__array__()
        points = r_OC_nodes[:, None] + (
            A_IB_nodes @ self._ctrl_pts_bezier_circle
        ).swapaxes(1, 2)
        self._body_points[:] = points.reshape((-1, 3))
        self._ugrid.Modified()

        # set strain data
        if strain:
            _, B_gamma, B_kappa = self._eval(q_rod)
            self._strain[:, :3] = B_gamma
            self._strain[:, 3:] = B_kappa

    def export(self, sol_i, **kwargs):
        self._update_ugrid(sol_i, strain=True)
        return self._ugrid

    def to_vtk_actors(self):
        filter = vtkDataSetSurfaceFilter()
        filter.SetInputData(self._ugrid)
        filter.SetNonlinearSubdivisionLevel(self._subdivision)

        mapper = vtkDataSetMapper()
        mapper.SetInputConnection(filter.GetOutputPort())

        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor([c / 255 for c in self._color])
        actor.GetProperty().SetOpacity(self._opacity)

        return [actor]

    def update_vtk_actors(self, sol_i):
        self._update_ugrid(sol_i, strain=False)


class DiscreteRod(DiscreteRodExport, CContribution, HContribution):
    def __init__(
        self,
        cross_section,
        material_model,
        nelement,
        Q,
        *,
        q0=None,
        u0=None,
        cross_section_inertias=CrossSectionInertias(),
        name="discrete_rod",
        damping_ratio=0,
        **kwargs
    ):
        self._jaxed = True
        self.cross_section = cross_section
        self.material_model = material_model
        self.nelement = nelement
        self.nnode = nelement + 1
        self.name = name
        self._damp_ratio = damping_ratio
        self._damping = damping_ratio > 0

        # total DOFs
        self.nq = 7 * self.nnode
        self.nu = 6 * self.nnode
        self.nla_S = self.nnode
        self.nla_c = self.nelement * (6 if not self._damping else 12)

        # centerline parameter of nodes
        self.xi_node = np.linspace(0, 1, self.nnode)

        CContribution.__init__(self, self.nla_c)
        DiscreteRodExport.__init__(
            self, nelement, self.xi_node, cross_section, **kwargs
        )
        HContribution.__init__(self)

        # stiffness matrices
        assert (
            cross_section._variable == material_model._variable
        ), "cross_section and material_model must both be variable or both be constant!"
        if material_model._variable:
            K_ga_els = []
            K_ka_els = []
            C_n_els = []
            C_m_els = []
            for el in range(nelement):
                xi = 0.5 * (self.xi_node[el] + self.xi_node[el + 1])
                K_ga_els.append(material_model.C_n(xi))
                K_ka_els.append(material_model.C_m(xi))
                C_n_els.append(material_model.C_n_inv(xi))
                C_m_els.append(material_model.C_m_inv(xi))
        else:
            K_ga_els = [material_model.C_n] * nelement
            K_ka_els = [material_model.C_m] * nelement
            C_n_els = [material_model.C_n_inv] * nelement
            C_m_els = [material_model.C_m_inv] * nelement
        self.K_ga_els = np.array(K_ga_els)
        self.K_ka_els = np.array(K_ka_els)
        self.C_n_els = np.array(C_n_els)
        self.C_m_els = np.array(C_m_els)
        if self._damping:
            self.K_ga_damp_els = self.K_ga_els * self._damp_ratio
            self.K_ka_damp_els = self.K_ka_els * self._damp_ratio
            self.C_n_damp_els = self.C_n_els / self._damp_ratio
            self.C_m_damp_els = self.C_m_els / self._damp_ratio

        self.q0 = Q if q0 is None else np.asarray(q0)
        self.u0 = np.zeros(self.nu, dtype=float) if u0 is None else np.asarray(u0)
        self.la_S0 = np.zeros(self.nla_S, dtype=float)

        # slices of DOFs
        self.elDOF = [slice(7 * el, 7 * (el + 2)) for el in range(self.nelement)]
        self.elDOF_u = [slice(6 * el, 6 * (el + 2)) for el in range(self.nelement)]
        self.elDOF_la_c = [
            (
                slice(6 * el, 6 * (el + 1))
                if not self._damping
                else slice(12 * el, 12 * (el + 1))
            )
            for el in range(self.nelement)
        ]
        self.nodalDOF = [slice(7 * n, 7 * (n + 1)) for n in range(self.nnode)]
        self.nodalDOF_r = [slice(7 * n, 7 * n + 3) for n in range(self.nnode)]
        self.nodalDOF_p = [slice(7 * n + 3, 7 * (n + 1)) for n in range(self.nnode)]
        self.nodalDOF_u = [slice(6 * n, 6 * (n + 1)) for n in range(self.nnode)]
        self.nodalDOF_r_u = [slice(6 * n, 6 * n + 3) for n in range(self.nnode)]
        self.nodalDOF_p_u = [slice(6 * n + 3, 6 * (n + 1)) for n in range(self.nnode)]

        # element lengths
        self.L_els = np.array(
            [
                norm(Q[self.nodalDOF_r[el + 1]] - Q[self.nodalDOF_r[el]])
                for el in range(self.nelement)
            ]
        )
        # rod length
        self.L = np.sum(self.L_els)

        self.__init_coo__(cross_section_inertias)

        self.__jit_func__()

        # reference strain
        _, self.Be_gamma0, self.Be_kappa0 = self._eval(Q)

    def __jit_func__(self):
        self._eval = jit(
            lambda q: DiscreteRod._eval_els(DiscreteRod._gen_element_q(q), self.L_els)
        )

        self.__q_dot_jit = jit(self.q_dot_jax)

        self.__q_dot_q_jit = jit(self.q_dot_q_jax)

        self.__h_jit = jit(self.h_jax)

        self.__h_u_jit = jit(self.h_u_jax)

        self.__la_c_jit = jit(self.la_c_jax)

        self.__c_jit = jit(self.c_jax)

        self.__c_q_jit = jit(self.c_q_jax)

        if self._damping:

            def c_u_jax(t, q, u, la_c):
                return DiscreteRod._c_damp_u_els(
                    DiscreteRod._gen_element_q(q),
                    DiscreteRod._gen_element_u(u),
                    self.L_els,
                ).ravel()

            self.c_u_jax = c_u_jax
            self.c_u_jax_row = self._c_u_coo.row
            self.c_u_jax_col = self._c_u_coo.col

            c_u_jit = jit(c_u_jax)

            def c_u(t, q, u, la_c):
                self._c_u_coo.data = c_u_jit(q, u)
                return self._c_u_coo

            self.c_u = c_u

        self.__W_c_jit = jit(self.W_c_jax)

        self.__Wla_c_q_jit = jit(self.Wla_c_q_jax)

        self._alpha = jit(self._alpha_jax)

    def __init_coo__(self, cross_section_inertias):
        # M
        self.constant_mass_matrix = True
        _M_coo = CooMatrix((self.nu, self.nu))
        row1 = col1 = np.array(_slice_to_array(self.nodalDOF_r_u)).flatten()
        ptr, row2, col2 = _combine_indices(self.nodalDOF_p_u, self.nodalDOF_p_u)
        _M_coo.row = np.concatenate((row1, row2))
        _M_coo.col = np.concatenate((col1, col2))
        _M_coo.data = np.empty_like(_M_coo.col, dtype=float)
        self._B_Theta_C = []
        for n in range(self.nnode):
            if n == 0:
                L_node = self.L_els[0] / 2
            elif n == self.nnode - 1:
                L_node = self.L_els[n - 1] / 2
            else:
                L_node = (self.L_els[n] + self.L_els[n - 1]) / 2
            if cross_section_inertias._variable:
                xi = self.xi_node[n]
                mass = cross_section_inertias.A_rho0(xi) * L_node
                B_Theta_C = cross_section_inertias.B_I_rho0(xi) * L_node
            else:
                mass = cross_section_inertias.A_rho0 * L_node
                B_Theta_C = cross_section_inertias.B_I_rho0 * L_node
            self._B_Theta_C.append(B_Theta_C)
            _M_coo.data[3 * n : 3 * (n + 1)] = mass
            _M_coo.data[self.nnode * 3 + ptr[n] : self.nnode * 3 + ptr[n + 1]] = (
                B_Theta_C.flatten()
            )
        self._M_coo = _M_coo.asformat("coo")
        self._M_coo.eliminate_zeros()
        self._B_Theta_C = np.array(self._B_Theta_C)

        # c_la_c
        _c_la_c_coo = CooMatrix((self.nla_c, self.nla_c))
        _, _c_la_c_coo.row, _c_la_c_coo.col = _combine_indices(
            self.elDOF_la_c, self.elDOF_la_c
        )
        c_la_c_els = (
            np.zeros((self.nelement, 6, 6), dtype=float)
            if not self._damping
            else np.zeros((self.nelement, 12, 12), dtype=float)
        )
        for el in range(self.nelement):
            c_la_c = c_la_c_els[el]
            c_la_c[:3, :3] = self.C_n_els[el]
            c_la_c[3:6, 3:6] = self.C_m_els[el]
            if self._damping:
                c_la_c[6:9, 6:9] = self.C_n_damp_els[el]
                c_la_c[9:, 9:] = self.C_m_damp_els[el]
            c_la_c *= self.L_els[el]
        _c_la_c_coo.data = c_la_c_els.ravel()
        self._c_la_c_coo = _c_la_c_coo.asformat("coo")
        self._c_la_c_coo.eliminate_zeros()

        # c_q
        self._c_q_coo = CooMatrix((self.nla_c, self.nq))
        _, self._c_q_coo.row, self._c_q_coo.col = _combine_indices(
            self.elDOF_la_c, self.elDOF
        )
        # c_u
        self._c_u_coo = CooMatrix((self.nla_c, self.nu))
        _, self._c_u_coo.row, self._c_u_coo.col = _combine_indices(
            self.elDOF_la_c, self.elDOF_u
        )
        # W_c
        self._W_c_coo = CooMatrix((self.nu, self.nla_c))
        _, self._W_c_coo.row, self._W_c_coo.col = _combine_indices(
            self.elDOF_u, self.elDOF_la_c
        )
        # Wla_c_q
        self._Wla_c_q_coo = CooMatrix((self.nu, self.nq))
        _, self._Wla_c_q_coo.row, self._Wla_c_q_coo.col = _combine_indices(
            self.elDOF_u, self.elDOF
        )
        # q_dot_q
        self._q_dot_q_coo = CooMatrix((self.nq, self.nq))
        _, self._q_dot_q_coo.row, self._q_dot_q_coo.col = _combine_indices(
            self.nodalDOF_p, self.nodalDOF_p
        )
        # q_dot_u
        self._q_dot_u_coo = CooMatrix((self.nq, self.nu))
        self._q_dot_u_coo.row = np.array(_slice_to_array(self.nodalDOF_r)).flatten()
        self._q_dot_u_coo.col = np.array(_slice_to_array(self.nodalDOF_r_u)).flatten()
        self._q_dot_u_coo.data = np.ones((len(self._q_dot_u_coo.col),), dtype=float)
        for n in range(self.nnode):
            nodalDOF_p = self.nodalDOF_p[n]
            nodalDOF_p_u = self.nodalDOF_p_u[n]
            self._q_dot_u_coo[n, nodalDOF_p, nodalDOF_p_u] = np.empty((4, 3))
        # h_u
        self._h_u_coo = CooMatrix((self.nu, self.nu))
        _, self._h_u_coo.row, self._h_u_coo.col = _combine_indices(
            self.nodalDOF_p_u, self.nodalDOF_p_u
        )
        # g_S_q
        self._g_S_q_coo = CooMatrix((self.nla_S, self.nq))
        _, self._g_S_q_coo.row, self._g_S_q_coo.col = _combine_indices(
            np.arange(self.nnode)[:, None],
            self.nodalDOF_p,
        )

        self.q_dot_q_jax_row = self._q_dot_q_coo.row
        self.q_dot_q_jax_col = self._q_dot_q_coo.col

        self.h_u_jax_row = self._h_u_coo.row
        self.h_u_jax_col = self._h_u_coo.col

        self.q_dot_u_jax_row = self._q_dot_u_coo.row
        self.q_dot_u_jax_col = self._q_dot_u_coo.col

        self.M_jax_row = self._M_coo.row
        self.M_jax_col = self._M_coo.col

        self.g_S_q_jax_row = self._g_S_q_coo.row
        self.g_S_q_jax_col = self._g_S_q_coo.col

        self.c_q_jax_row = self._c_q_coo.row
        self.c_q_jax_col = self._c_q_coo.col

        self.W_c_jax_row = self._W_c_coo.row
        self.W_c_jax_col = self._W_c_coo.col

        self.Wla_c_q_jax_row = self._Wla_c_q_coo.row
        self.Wla_c_q_jax_col = self._Wla_c_q_coo.col

    @staticmethod
    @jit
    def _gen_element_q(q):
        nelement = q.shape[0] // 7 - 1
        q_nodes = q[: (nelement + 1) * 7].reshape(nelement + 1, 7)
        return jnp.concatenate([q_nodes[:-1], q_nodes[1:]], axis=1)  # (nelement, 14)

    @staticmethod
    @jit
    def _gen_element_u(u):
        nelement = u.shape[0] // 6 - 1
        u_nodes = u[: (nelement + 1) * 6].reshape(nelement + 1, 6)
        return jnp.concatenate([u_nodes[:-1], u_nodes[1:]], axis=1)  # (nelement, 12)

    @staticmethod
    @jit
    def _c_damp_u_el(qe, ue, Le):
        Be_gamma_dot_ue, Be_kappa_dot_ue = DiscreteRod._eval_dot_u_el(qe, ue, Le)
        return jnp.concatenate(
            [jnp.zeros((6, 12)), Be_gamma_dot_ue, Be_kappa_dot_ue], axis=0
        ) * (-Le)

    _c_damp_u_els = jit(vmap(_c_damp_u_el.__func__))

    @staticmethod
    @jit
    def _eval_common(qe, Le):
        inv_Le = 1.0 / Le

        r_OC0 = qe[:3]
        r_OC1 = qe[7:10]
        P0 = qe[3:7]
        P1 = qe[10:14]

        r_OC_s = (r_OC1 - r_OC0) * inv_Le

        Pe = 0.5 * (P0 + P1)
        P_s = (P1 - P0) * inv_Le

        A_IBe = mj.Exp_SO3_quat(Pe)
        Te = mj.T_SO3_quat(Pe)

        return r_OC_s, Pe, P_s, A_IBe, Te

    @staticmethod
    @jit
    def _eval_dot_common(ue, Le):
        inv_Le = 1.0 / Le

        v_C0 = ue[:3]
        v_C1 = ue[6:9]
        B0_Omega = ue[3:6]
        B1_Omega = ue[9:12]

        v_C_s = (v_C1 - v_C0) * inv_Le

        Be_Omega = 0.5 * (B0_Omega + B1_Omega)
        Be_Omega_s = (B1_Omega - B0_Omega) * inv_Le

        return v_C_s, Be_Omega, Be_Omega_s

    @staticmethod
    @jit
    def _eval_el(qe, Le):
        r_OC_s, _, P_s, A_IBe, Te = DiscreteRod._eval_common(qe, Le)

        Be_gamma = A_IBe.T @ r_OC_s
        Be_kappa = Te @ P_s

        return A_IBe, Be_gamma, Be_kappa

    _eval_els = jit(vmap(_eval_el.__func__))

    @staticmethod
    @jit
    def _eval_q_el(qe, Le):
        r_OC_s, Pe, P_s, A_IBe, Te = DiscreteRod._eval_common(qe, Le)
        inv_Le = 1.0 / Le

        A_IBe_Pe = mj.Exp_SO3_quat_P(Pe)  # (3,3,4)
        T_Pe = mj.T_SO3_quat_P(Pe)  # (3,4,4)

        # Be_gamma_qe = (A_IBe.T @ (r_OC1 - r_OC0) / Le)_qe
        Be_gamma_r1 = A_IBe.T * inv_Le
        Be_gamma_P1 = 0.5 * jnp.einsum("ijk,i->jk", A_IBe_Pe, r_OC_s)  # (3,4)
        Be_gamma_qe = jnp.concatenate(
            [-Be_gamma_r1, Be_gamma_P1, Be_gamma_r1, Be_gamma_P1], axis=1
        )

        # Be_kappa_qe = (Te @ (P1 - P0) / Le)_qe
        Be_kappa_P1_r = Te * inv_Le
        Be_kappa_P1_l = 0.5 * jnp.einsum("ijk,j->ik", T_Pe, P_s)  # (3,4)
        Be_kappa_qe = jnp.concatenate(
            [Z3, Be_kappa_P1_l - Be_kappa_P1_r, Z3, Be_kappa_P1_l + Be_kappa_P1_r],
            axis=1,
        )

        return A_IBe_Pe, Be_gamma_qe, Be_kappa_qe

    @staticmethod
    @jit
    def _eval_dot_el(qe, ue, Le):
        A_IBe, Be_gamma, Be_kappa = DiscreteRod._eval_el(qe, Le)
        v_C_s, Be_Omega, Be_Omega_s = DiscreteRod._eval_dot_common(ue, Le)

        Be_gamma_dot = A_IBe.T @ v_C_s - mj.cross3(Be_Omega, Be_gamma)
        Be_kappa_dot = Be_Omega_s - mj.cross3(Be_Omega, Be_kappa)

        return Be_gamma_dot, Be_kappa_dot

    @staticmethod
    @jit
    def _eval_dot_q_el(qe, ue, Le):
        A_IBe_Pe, Be_gamma_qe, Be_kappa_qe = DiscreteRod._eval_q_el(qe, Le)
        v_C_s, Be_Omega, _ = DiscreteRod._eval_dot_common(ue, Le)

        common = 0.5 * jnp.einsum("ijk,i->jk", A_IBe_Pe, v_C_s)  # (3,4)

        # Be_gamma_dot = A_IBe.T @ (v_C1 - v_C0) / Le - Be_Omega x Be_gamma
        Be_gamma_dot_qe = (
            jnp.concatenate([Z3, common, Z3, common], axis=1)
            - mj.ax2skew(Be_Omega) @ Be_gamma_qe
        )
        # Be_kappa_dot = (B1_Omega - B0_Omega) / Le - Be_Omega x Be_kappa
        Be_kappa_dot_qe = -mj.ax2skew(Be_Omega) @ Be_kappa_qe

        return Be_gamma_dot_qe, Be_kappa_dot_qe

    @staticmethod
    @jit
    def _eval_dot_u_el(qe, ue, Le):
        A_IBe, Be_gamma, Be_kappa = DiscreteRod._eval_el(qe, Le)
        inv_Le = 1.0 / Le

        # -Omega x a = a~ Omega, with Be_Omega = 0.5 * (B0_Omega + B1_Omega)
        Be_gamma_tilde_half = 0.5 * mj.ax2skew(Be_gamma)
        Be_kappa_tilde_half = 0.5 * mj.ax2skew(Be_kappa)

        # Be_gamma_dot = A_IBe.T @ (v_C1 - v_C0) / Le - Be_Omega x Be_gamma
        Be_gamma_dot_v1 = A_IBe.T * inv_Le
        Be_gamma_dot_ue = jnp.concatenate(
            [
                -Be_gamma_dot_v1,
                Be_gamma_tilde_half,
                Be_gamma_dot_v1,
                Be_gamma_tilde_half,
            ],
            axis=1,
        )

        # Be_kappa_dot = (B1_Omega - B0_Omega) / Le - Be_Omega x Be_kappa
        I3_Le = jnp.eye(3) * inv_Le
        Be_kappa_dot_ue = jnp.concatenate(
            [Z3, Be_kappa_tilde_half - I3_Le, Z3, Be_kappa_tilde_half + I3_Le],
            axis=1,
        )

        return Be_gamma_dot_ue, Be_kappa_dot_ue

    def _element_number(self, xi):
        num = jnp.floor(xi * self.nelement + XI_TOL).astype(int)
        return jnp.clip(num, 0, self.nelement - 1)

    def _view_element_q(self, q):
        stride = q.strides[0]
        return as_strided(q, shape=(self.nelement, 14), strides=(stride * 7, stride))

    def _view_element_la_c(self, la_c):
        return la_c.reshape((self.nelement, -1))

    def _view_nodal_q(self, q):
        return q.reshape((self.nnode, 7))

    def _view_nodal_u(self, u):
        return u.reshape((self.nnode, 6))

    # def nodes(self, q):
    #     """Returns nodal position coordinates"""
    #     q_body = q[self.qDOF]
    #     return np.array([q_body[nodalDOF] for nodalDOF in self.nodalDOF_r]).T

    @staticmethod
    def straight_configuration(
        nelement,
        L,
        r_OP0=np.zeros(3, dtype=float),
        A_IB0=np.eye(3, dtype=float),
    ):
        nnode = nelement + 1
        x0 = np.linspace(0, L, num=nnode)
        y0 = np.zeros(nnode)
        z0 = np.zeros(nnode)
        r_OC = np.vstack((x0, y0, z0))
        r_OC = r_OP0 + (A_IB0 @ r_OC).T
        P = np.repeat(Log_SO3_quat(A_IB0)[None, :], nnode, axis=0)
        return np.hstack((r_OC, P)).flatten()

    @staticmethod
    def serret_frenet_configuration(
        nelement,
        r_OP,
        r_OP_xi,
        r_OP_xixi,
        xi1,
        alpha=0.0,
        r_OP0=jnp.zeros(3, dtype=float),
        A_IB0=jnp.eye(3, dtype=float),
    ):
        """Compute generalized position coordinates for a pre-curved rod along curve r_OP. The cross-section orientations are based on the Serret-Frenet equations and afterwards rotated by alpha."""
        nnodes_r = nelement + 1

        r_OP, r_OP_xi, r_OP_xixi = check_time_derivatives(r_OP, r_OP_xi, r_OP_xixi)
        alpha, _, _ = check_time_derivatives(alpha, None, None)

        xis = np.linspace(0, xi1, nnodes_r)

        # nodal positions and unit quaternions
        r0 = np.zeros((nnodes_r, 3))
        p0 = np.zeros((nnodes_r, 4))

        for i, xii in enumerate(xis):
            r0[i] = r_OP0 + A_IB0 @ r_OP(xii)
            r_xi = r_OP_xi(xii)
            r_xixi = r_OP_xixi(xii)
            ex = r_xi / norm(r_xi)
            ey = r_xixi - ex * (ex @ r_xixi)
            ey = ey / norm(ey)
            A_B0B = np.vstack([ex, ey, cross3(ex, ey)]).T
            A_IB = A_IB0 @ A_B0B @ A_IB_basic(alpha(xii)).x
            p0[i] = Log_SO3_quat(A_IB)

        # check for the right quaternion hemisphere
        for i in range(nnodes_r - 1):
            inner = p0[i] @ p0[i + 1]
            if inner < 0:
                p0[i + 1] *= -1

        return np.concatenate([r0, p0], axis=1).flatten()

    @staticmethod
    def pose_configuration(
        nelement,
        B0_r_C0Ci,
        A_B0Bi,
        r_OC0=jnp.zeros(3, dtype=float),
        A_IB0=jnp.eye(3, dtype=float),
    ):
        """Compute generalized position coordinates for a pre-curved rod with centerline curve r_OP and orientation of A_IB."""
        nnodes_r = nelement + 1

        assert callable(B0_r_C0Ci), "r_OP must be callable!"
        assert callable(A_B0Bi), "A_IB must be callable!"

        xis = np.linspace(0, 1, nnodes_r)

        # nodal positions and unit quaternions
        r0 = np.zeros((nnodes_r, 3))
        p0 = np.zeros((nnodes_r, 4))

        for i, xii in enumerate(xis):
            r0[i] = r_OC0 + A_IB0 @ B0_r_C0Ci(xii)
            A_IBi = A_IB0 @ A_B0Bi(xii)
            p0[i] = Log_SO3_quat(A_IBi)

        # check for the right quaternion hemisphere
        for i in range(nnodes_r - 1):
            inner = p0[i] @ p0[i + 1]
            if inner < 0:
                p0[i + 1] *= -1

        return np.concatenate([r0, p0], axis=1).flatten()

    #####################
    # kinematic equations
    #####################
    @staticmethod
    @jit
    def _q_dot_node(q, u):
        T = mj.T_SO3_inv_quat(q[3:], normalize=False) @ u[3:]
        return jnp.concatenate([u[:3], T])

    _q_dot_nodes = jit(vmap(_q_dot_node.__func__))

    def q_dot_jax(self, t, q, u):
        return DiscreteRod._q_dot_nodes(q.reshape((-1, 7)), u.reshape((-1, 6))).ravel()

    def q_dot(self, t, q, u):
        return self.__q_dot_jit(t, q, u)

    @staticmethod
    @jit
    def _p_dot_p_node(q, u):
        return u[3:] @ mj.T_SO3_inv_quat_P(q[3:], normalize=False)

    _p_dot_p_nodes = jit(vmap(_p_dot_p_node.__func__))

    def q_dot_q_jax(self, t, q, u):
        return DiscreteRod._p_dot_p_nodes(
            q.reshape((-1, 7)), u.reshape((-1, 6))
        ).ravel()

    def q_dot_q(self, t, q, u):
        self._q_dot_q_coo.data = self.__q_dot_q_jit(t, q, u)
        return self._q_dot_q_coo

    def q_dot_u_jax(self, t, q, u):
        T_SO3_inv_quat_nodes = mj.T_SO3_inv_quat_batch(
            self._view_nodal_q(q)[:, 3:], normalize=False
        ).ravel()
        return jnp.concatenate(
            [self._q_dot_u_coo.data[: -len(T_SO3_inv_quat_nodes)], T_SO3_inv_quat_nodes]
        )

    def q_dot_u(self, t, q):
        T_SO3_inv_quat_nodes = (
            mj.T_SO3_inv_quat_batch(self._view_nodal_q(q)[:, 3:], normalize=False)
            .__array__()
            .ravel()
        )
        self._q_dot_u_coo.data[-len(T_SO3_inv_quat_nodes) :] = T_SO3_inv_quat_nodes
        return self._q_dot_u_coo

    def step_callback(self, t, q, u):
        p = q.reshape((self.nnode, 7))[:, 3:]
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        return q, u

    #####################
    # equations of motion
    #####################
    def M_jax(self, t, q):
        return self._M_coo.data

    def M(self, t, q):
        return self._M_coo

    @staticmethod
    @jit
    def _h_node(u, B_Theta_C):
        B_omega_IB = u[3:]
        tmp = B_Theta_C @ B_omega_IB
        cross = mj.cross3(tmp, B_omega_IB)
        return jnp.pad(cross, (3, 0))

    _h_nodes = jit(vmap(_h_node.__func__))

    def h_jax(self, t, q, u):
        return DiscreteRod._h_nodes(u.reshape((-1, 6)), self._B_Theta_C).ravel()

    def h(self, t, q, u):
        return self.__h_jit(t, q, u)

    @staticmethod
    @jit
    def _h_u_node(B_omega_IB, B_Theta_C):
        return mj.ax2skew(B_Theta_C @ B_omega_IB) - mj.ax2skew(B_omega_IB) @ B_Theta_C

    _h_u_nodes = jit(vmap(_h_u_node.__func__))

    def h_u_jax(self, t, q, u):
        return DiscreteRod._h_u_nodes(
            u.reshape((-1, 6))[:, 3:], self._B_Theta_C
        ).ravel()

    def h_u(self, t, q, u):
        self._h_u_coo.data = self.__h_u_jit(t, q, u)
        return self._h_u_coo

    #####################################################
    # stabilization conditions for the kinematic equation
    #####################################################
    def g_S_jax(self, t, q):
        p = self._view_nodal_q(q)[:, 3:]
        return jnp.einsum("ij,ij->i", p, p) - 1

    def g_S(self, t, q):
        p = self._view_nodal_q(q)[:, 3:]
        return np.einsum("ij,ij->i", p, p) - 1

    def g_S_q_jax(self, t, q):
        p = self._view_nodal_q(q)[:, 3:]
        return (2 * p).ravel()

    def g_S_q(self, t, q):
        p = self._view_nodal_q(q)[:, 3:]
        self._g_S_q_coo.data = (2 * p).ravel()
        return self._g_S_q_coo

    ############
    # compliance
    ############
    @staticmethod
    @jit
    def _la_c_el(qe, Le, Be_gamma0, Be_kappa0, K_ga, K_ka):
        _, Be_gamma, Be_kappa = DiscreteRod._eval_el(qe, Le)
        Be_n = K_ga @ (Be_gamma - Be_gamma0)
        Be_m = K_ka @ (Be_kappa - Be_kappa0)
        return jnp.concatenate([Be_n, Be_m])

    _la_c_els = jit(vmap(_la_c_el.__func__))

    @staticmethod
    @jit
    def _la_c_damp_el(
        qe, ue, Le, Be_gamma0, Be_kappa0, K_ga, K_ka, K_ga_damp, K_ka_damp
    ):
        la_c_12 = DiscreteRod._la_c_el(qe, Le, Be_gamma0, Be_kappa0, K_ga, K_ka)
        Be_gamma_dot, Be_kappa_dot = DiscreteRod._eval_dot_el(qe, ue, Le)
        Be_n_damp = K_ga_damp @ Be_gamma_dot
        Be_m_damp = K_ka_damp @ Be_kappa_dot
        return jnp.concatenate([la_c_12, Be_n_damp, Be_m_damp])

    _la_c_damp_els = jit(vmap(_la_c_damp_el.__func__))

    def la_c_jax(self, t, q, u):
        if not self._damping:
            return DiscreteRod._la_c_els(
                DiscreteRod._gen_element_q(q),
                self.L_els,
                self.Be_gamma0,
                self.Be_kappa0,
                self.K_ga_els,
                self.K_ka_els,
            ).ravel()
        else:
            return DiscreteRod._la_c_damp_els(
                DiscreteRod._gen_element_q(q),
                DiscreteRod._gen_element_u(u),
                self.L_els,
                self.Be_gamma0,
                self.Be_kappa0,
                self.K_ga_els,
                self.K_ka_els,
                self.K_ga_damp_els,
                self.K_ka_damp_els,
            ).ravel()

    def la_c(self, t, q, u):
        return self.__la_c_jit(t, q, u)

    @staticmethod
    @jit
    def _c_el(qe, la_c, Le, Be_gamma0, Be_kappa0, C_n, C_m):
        _, Be_gamma, Be_kappa = DiscreteRod._eval_el(qe, Le)
        B_n, B_m = la_c[:3], la_c[3:]

        c1 = (C_n @ B_n - (Be_gamma - Be_gamma0)) * Le
        c2 = (C_m @ B_m - (Be_kappa - Be_kappa0)) * Le

        return jnp.concatenate([c1, c2])

    _c_els = jit(vmap(_c_el.__func__))

    @staticmethod
    @jit
    def _c_damp_el(
        qe, ue, la_c, Le, Be_gamma0, Be_kappa0, C_n, C_m, C_n_damp, C_m_damp
    ):
        c12 = DiscreteRod._c_el(qe, la_c[:6], Le, Be_gamma0, Be_kappa0, C_n, C_m)
        Be_gamma_dot, Be_kappa_dot = DiscreteRod._eval_dot_el(qe, ue, Le)
        Be_n_damp, Be_m_damp = la_c[6:9], la_c[9:]

        c3 = (C_n_damp @ Be_n_damp - Be_gamma_dot) * Le
        c4 = (C_m_damp @ Be_m_damp - Be_kappa_dot) * Le

        return jnp.concatenate([c12, c3, c4])

    _c_damp_els = jit(vmap(_c_damp_el.__func__))

    def c_jax(self, t, q, u, la_c):
        if not self._damping:
            return DiscreteRod._c_els(
                DiscreteRod._gen_element_q(q),
                la_c.reshape((self.nelement, -1)),
                self.L_els,
                self.Be_gamma0,
                self.Be_kappa0,
                self.C_n_els,
                self.C_m_els,
            ).ravel()
        else:
            return DiscreteRod._c_damp_els(
                DiscreteRod._gen_element_q(q),
                DiscreteRod._gen_element_u(u),
                la_c.reshape((self.nelement, -1)),
                self.L_els,
                self.Be_gamma0,
                self.Be_kappa0,
                self.C_n_els,
                self.C_m_els,
                self.C_n_damp_els,
                self.C_m_damp_els,
            ).ravel()

    def c(self, t, q, u, la_c):
        return self.__c_jit(t, q, u, la_c)

    def c_la_c(self):
        return self._c_la_c_coo

    @staticmethod
    @jit
    def _c_q_el(qe, Le):
        _, Be_gamma_qe, Be_kappa_qe = DiscreteRod._eval_q_el(qe, Le)
        return jnp.concatenate([Be_gamma_qe, Be_kappa_qe], axis=0) * (-Le)

    _c_q_els = jit(vmap(_c_q_el.__func__))

    @staticmethod
    @jit
    def _c_damp_q_el(qe, ue, Le):
        _, Be_gamma_qe, Be_kappa_qe = DiscreteRod._eval_q_el(qe, Le)
        Be_gamma_dot_qe, Be_kappa_dot_qe = DiscreteRod._eval_dot_q_el(qe, ue, Le)
        return jnp.concatenate(
            [Be_gamma_qe, Be_kappa_qe, Be_gamma_dot_qe, Be_kappa_dot_qe], axis=0
        ) * (-Le)

    _c_damp_q_els = jit(vmap(_c_damp_q_el.__func__))

    def c_q_jax(self, t, q, u, la_c):
        if not self._damping:
            return DiscreteRod._c_q_els(
                DiscreteRod._gen_element_q(q), self.L_els
            ).ravel()
        else:
            return DiscreteRod._c_damp_q_els(
                DiscreteRod._gen_element_q(q),
                DiscreteRod._gen_element_u(u),
                self.L_els,
            ).ravel()

    def c_q(self, t, q, u, la_c):
        self._c_q_coo.data = self.__c_q_jit(t, q, u, la_c)
        return self._c_q_coo

    @staticmethod
    @jit
    def _W_c_el(qe, Le):
        A_IBe, Be_gamma, Be_kappa = DiscreteRod._eval_el(qe, Le)
        s1 = 0.5 * Le * mj.ax2skew(Be_gamma)
        s2 = 0.5 * Le * mj.ax2skew(Be_kappa)

        row1 = jnp.concatenate([A_IBe, Z3], axis=1)
        row2 = jnp.concatenate([s1, E3 + s2], axis=1)
        row3 = jnp.concatenate([-A_IBe, Z3], axis=1)
        row4 = jnp.concatenate([s1, -E3 + s2], axis=1)

        return jnp.concatenate([row1, row2, row3, row4], axis=0)

    _W_c_els = jit(vmap(_W_c_el.__func__))

    @staticmethod
    @jit
    def _W_c_damp_el(qe, Le):
        W_c_el = DiscreteRod._W_c_el(qe, Le)
        return jnp.concatenate([W_c_el, W_c_el], axis=1)

    _W_c_damp_els = jit(vmap(_W_c_damp_el.__func__))

    def W_c_jax(self, t, q):
        if not self._damping:
            return DiscreteRod._W_c_els(
                DiscreteRod._gen_element_q(q), self.L_els
            ).ravel()
        else:
            return DiscreteRod._W_c_damp_els(
                DiscreteRod._gen_element_q(q), self.L_els
            ).ravel()

    def W_c(self, t, q):
        self._W_c_coo.data = self.__W_c_jit(t, q)
        return self._W_c_coo

    @staticmethod
    @jit
    def _Wla_c_q_el(qe, la_c, Le):
        A_IBe_Pe, Be_gamma_qe, Be_kappa_qe = DiscreteRod._eval_q_el(qe, Le)

        Be_n = la_c[:3]
        Be_m = la_c[3:]

        n_Pe = 0.5 * jnp.einsum("ijk,j->ik", A_IBe_Pe, Be_n)
        n_qe = jnp.concatenate([Z3, n_Pe, Z3, n_Pe], axis=1)  # (3,14)

        common = (
            -0.5
            * Le
            * (
                jnp.cross(Be_n[:, None], Be_gamma_qe, axis=0)
                + jnp.cross(Be_m[:, None], Be_kappa_qe, axis=0)
            )
        )

        return jnp.concatenate([n_qe, common, -n_qe, common], axis=0)

    _Wla_c_q_els = jit(vmap(_Wla_c_q_el.__func__))

    @staticmethod
    @jit
    def _Wla_c_q_damp_el(qe, la_c, Le):
        _la_c = la_c[:6] + la_c[6:]
        return DiscreteRod._Wla_c_q_el(qe, _la_c, Le)

    _Wla_c_q_damp_els = jit(vmap(_Wla_c_q_damp_el.__func__))

    def Wla_c_q_jax(self, t, q, la_c):
        if not self._damping:
            return DiscreteRod._Wla_c_q_els(
                DiscreteRod._gen_element_q(q),
                la_c.reshape((self.nelement, -1)),
                self.L_els,
            ).ravel()
        else:
            return DiscreteRod._Wla_c_q_damp_els(
                DiscreteRod._gen_element_q(q),
                la_c.reshape((self.nelement, -1)),
                self.L_els,
            ).ravel()

    def Wla_c_q(self, t, q, la_c):
        self._Wla_c_q_coo.data = self.__Wla_c_q_jit(t, q, la_c)
        return self._Wla_c_q_coo

    def _alpha_jax(self, xi):
        num = self._element_number(xi)
        xi_node = jnp.array(self.xi_node)
        xi0 = xi_node[num]
        xi1 = xi_node[num + 1]
        alpha = (xi - xi0) / (xi1 - xi0)
        alpha = jnp.where(jnp.abs(alpha) < ALP_TOL, 0.0, alpha)
        alpha = jnp.where(jnp.abs(alpha - 1.0) < ALP_TOL, 1.0, alpha)
        return jnp.clip(alpha, 0.0, 1.0)

    def _is_node(self, xi):
        # evaluated in numpy so that it can be used for python branching inside jit
        x = xi * self.nelement
        return bool(np.abs(x - np.round(x)) < XI_TOL)

    ####################################################
    # interactions with other bodies and the environment
    ####################################################
    def local_qDOF_P(self, xi):
        s = self.elDOF[self._element_number(xi)]
        alpha = self._alpha(xi)
        if alpha == 0:
            return slice(s.start, s.start + 7)
        elif alpha == 1:
            return slice(s.stop - 7, s.stop)
        else:
            return s

    def local_uDOF_P(self, xi):
        s = self.elDOF_u[self._element_number(xi)]
        alpha = self._alpha(xi)
        if alpha == 0:
            return slice(s.start, s.start + 6)
        elif alpha == 1:
            return slice(s.stop - 6, s.stop)
        else:
            return s

    ##########################
    # r_OP / A_IB contribution
    ##########################
    def r_OP(self, t, qe, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.r_OP(qe, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.r_OP(alpha, qe, B_r_CP)

    def r_OP_q(self, t, qe, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.r_OP_q(qe, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.r_OP_q(alpha, qe, B_r_CP)

    def v_P(self, t, qe, ue, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.v_P(qe, ue, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.v_P(alpha, qe, ue, B_r_CP)

    def v_P_q(self, t, qe, ue, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.v_P_q(qe, ue, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.v_P_q(alpha, qe, ue, B_r_CP)

    def J_P(self, t, qe, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.J_P(qe, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.J_P(alpha, qe, B_r_CP)

    def J_P_q(self, t, qe, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.J_P_q(qe, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.J_P_q(alpha, qe, B_r_CP)

    def a_P(self, t, qe, ue, ue_dot, xi, B_r_CP=jnp.zeros(3, dtype=float)):
        if self._is_node(xi):
            return NodeKinematics.a_P(qe, ue, ue_dot, B_r_CP)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.a_P(alpha, qe, ue, ue_dot, B_r_CP)

    def A_IB(self, t, qe, xi):
        if self._is_node(xi):
            return NodeKinematics.A_IB(qe)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.A_IB(alpha, qe)

    def A_IB_q(self, t, qe, xi):
        if self._is_node(xi):
            return NodeKinematics.A_IB_q(qe)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.A_IB_q(alpha, qe)

    def B_Omega(self, t, qe, ue, xi):
        if self._is_node(xi):
            return NodeKinematics.B_Omega(ue)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_Omega(alpha, ue)

    def B_Omega_q(self, t, qe, ue, xi):
        if self._is_node(xi):
            return NodeKinematics.B_Omega_q
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_Omega_q

    def B_J_R(self, t, qe, xi):
        if self._is_node(xi):
            return NodeKinematics.B_J_R
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_J_R(alpha)

    def B_J_R_q(self, t, qe, xi):
        if self._is_node(xi):
            return NodeKinematics.B_J_R_q
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_J_R_q

    def B_Psi(self, t, qe, ue, ue_dot, xi):
        if self._is_node(xi):
            return NodeKinematics.B_Psi(ue_dot)
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_Psi(alpha, ue_dot)

    def B_Psi_q(self, t, qe, ue, ue_dot, xi):
        if self._is_node(xi):
            return NodeKinematics.B_Psi_q
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_Psi_q

    def B_Psi_u(self, t, qe, ue, ue_dot, xi):
        if self._is_node(xi):
            return NodeKinematics.B_Psi_u
        else:
            alpha = self._alpha(xi)
            return ElementKinematics.B_Psi_u
