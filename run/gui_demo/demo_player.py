"""Demo of Scene + SolutionPlayer without any real cardillo model.

A fake "rod" contribution implements the same visual protocol as
cardillo.rods.DiscreteRod / RodTendon:

    to_vtk_actors()        -> list of actors (once)
    update_vtk_actors(sol_i)  (every frame, reads sol_i.q[self.qDOF])

Run:  python run/gui_demo/demo_player.py
"""

from types import SimpleNamespace

import numpy as np
from vtk import (
    vtkPoints,
    vtkCellArray,
    vtkPolyData,
    vtkPolyLine,
    vtkTubeFilter,
    vtkActor,
    vtkPolyDataMapper,
)

from cardillo.solver import Solution

from scene import Scene
from player import play


# ---------------------------------------------------------------------- #
# toy contribution: a polyline "rod" drawn as a tube, q = node positions
# ---------------------------------------------------------------------- #
class ToyRod:
    def __init__(self, nnode, qDOF, radius=4e-3, color=(80, 120, 200)):
        self.nnode = nnode
        self.qDOF = qDOF
        self._radius = radius
        self._color = color

        self._points = vtkPoints()
        self._points.SetNumberOfPoints(nnode)
        line = vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(nnode)
        for i in range(nnode):
            line.GetPointIds().SetId(i, i)
        cells = vtkCellArray()
        cells.InsertNextCell(line)
        self._polydata = vtkPolyData()
        self._polydata.SetPoints(self._points)
        self._polydata.SetLines(cells)

    def to_vtk_actors(self):
        tube = vtkTubeFilter()
        tube.SetInputData(self._polydata)
        tube.SetRadius(self._radius)
        tube.SetNumberOfSides(16)
        tube.CappingOn()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(tube.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*[c / 255 for c in self._color])
        return [actor]

    def update_vtk_actors(self, sol_i):
        r = sol_i.q[self.qDOF].reshape(-1, 3)
        for i, p in enumerate(r):
            self._points.SetPoint(i, *p)
        self._polydata.Modified()


# ---------------------------------------------------------------------- #
# fake "simulation": a bending cantilever tracking a moving tip reference
# ---------------------------------------------------------------------- #
def centerline(s, a, b, L):
    """Cantilever along x, tip deflection (a, b) in (y, z)."""
    xi = s / L
    return np.stack([s, a * xi**2, b * xi**2], axis=-1)


if __name__ == "__main__":
    L = 0.2
    nnode = 30
    s = np.linspace(0, L, nnode)

    t = np.arange(0, 10 + 1e-12, 0.01)
    # reference tip deflection and a lagged/overshooting "actual" one
    a_ref = 0.08 * np.sin(0.8 * t)
    b_ref = 0.06 * np.sin(1.3 * t + 0.5)
    lag = 0.3
    a = 0.08 * np.sin(0.8 * (t - lag)) * (1 + 0.1 * np.exp(-0.5 * t) * np.sin(6 * t))
    b = 0.06 * np.sin(1.3 * (t - lag) + 0.5)

    q = np.array([centerline(s, ai, bi, L).ravel() for ai, bi in zip(a, b)])
    tip = q[:, -3:]
    tip_ref = np.array([centerline(L, ai, bi, L) for ai, bi in zip(a_ref, b_ref)])

    rod = ToyRod(nnode, qDOF=np.arange(3 * nnode))
    system = SimpleNamespace(contributions=[rod])
    sol = Solution(system, t=t, q=q)

    # fake controller-rate signal on a coarser grid (like t_stat in your script)
    t_ctrl = t[::5]
    la = np.stack(
        [
            np.maximum(0, 10 * a[::5]),
            np.maximum(0, -10 * a[::5]),
            np.maximum(0, 10 * b[::5]),
            np.maximum(0, -10 * b[::5]),
        ],
        axis=1,
    )

    # ---- scene: what is drawn ----
    scene = Scene(system)
    scene.add_ground(-0.02, 0.25, -0.15, 0.15, z0=-0.12)
    scene.add_points(tip_ref[::100], radius=3e-3)  # some "set points"

    # ---- plots: what is shown next to it ----
    plots = {
        "tip y": {"y": tip[:, 1], "y_ref": tip_ref[:, 1]},
        "tip z": {"z": tip[:, 2], "z_ref": tip_ref[:, 2]},
        "tendon forces": {f"la{i + 1}": (t_ctrl, la[:, i]) for i in range(4)},
    }

    play(scene, sol, plots=plots, speed_up=1.0)
