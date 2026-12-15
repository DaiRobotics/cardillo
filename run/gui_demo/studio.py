"""Cardillo studio: build a system, inspect/edit initial values, run Newton.

Convention for user scripts
---------------------------
The system is still written by hand in a script, just wrapped in a function
whose keyword arguments (with defaults) become the GUI parameters:

    def build(rod_nelement=12, E=2.563e5, g_accel=9.81):
        system = System()
        ...                      # hand-written as usual
        system.assemble()
        return system            # or a dict with key "system"

Optional keys if a dict is returned:
    "scene_setup": callable(scene)   e.g. add a ground plane / set points

Hybrid mode
-----------
More contributions can be added in the GUI ("Add ▾", see contr_specs.py). On every
Build: build(**params) -> GUI contributions in order -> system.assemble().

assemble() is only called when the model structure changes (Build, adding /
editing / deleting a GUI contribution). Changing the initial state (Apply
initial state, "current frame as initial state") only writes the values; the
DOF layout and the jitted solver stay valid.
File > "Save model as script…" writes a new script whose build() calls the original one and
then contains the generated code of the GUI contributions.

Actors: the "Actors" tab lists every actor of the 3D view. Selecting an actor
selects its contribution (and all its actors), selecting a contribution selects
its actors; the checkbox shows / hides an actor. The panel below the list
edits common properties (color, opacity, representation, ...) of the selected
actors live.

Picking: a click (no drag) in the 3D view selects a contribution; the ⌖
buttons in the add/edit dialog pick ξ on a rod, a point, or a contribution.

Start it
--------
    python studio.py path/to/my_script.py      # looks for `build` in the script
    python studio.py                           # empty System(), model in the GUI
or from the script itself:
    from studio import studio; studio(build)   # studio() = empty System()

Threading
---------
Newton runs in a QThread. It never touches VTK; it only emits signals.
`system.step_callback` is wrapped during the solve to
  * report progress (load factor t in [0, 1]) + the current q for live view,
  * raise if the user pressed Stop (checked once per load step).
"""

import ast
from vtk import vtkCellPicker
import inspect
import runpy
import signal
import sys
import traceback
from dataclasses import replace
from time import perf_counter

import numpy as np

from pathlib import Path

from player import COLORS, PlaybackBar, VTKView, get_app  # imports PySide6 first
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from scene import Scene
from contr_specs import (
    CONTR_SPECS,
    Item,
    apply_items,
    default_params,
    export_script,
    items_from_saved,
    type_name_of,
)

from cardillo import System
from cardillo.solver import Newton, Solution, SolverOptions


# ====================================================================== #
# Newton in a background thread
# ====================================================================== #
class _Cancelled(Exception):
    pass


class NewtonWorker(QtCore.QObject):
    status = QtCore.Signal(str)
    progress = QtCore.Signal(float, object)  # load factor, q (copy)
    finished = QtCore.Signal(object, object)  # Solution, solver
    failed = QtCore.Signal(str)

    def __init__(self, system, solver, n_load_steps, options, live_fps=30):
        super().__init__()
        self.system = system
        self.solver = solver  # reused if the system did not change
        self.n_load_steps = n_load_steps
        self.options = options
        self._dt_live = 1.0 / live_fps
        self._stop = False

    def stop(self):
        self._stop = True

    @QtCore.Slot()
    def run(self):
        system = self.system
        original_cb = system.__dict__.get("step_callback")  # instance override?
        inner_cb = system.step_callback
        t_last = [-np.inf]

        def cb(t, q, u):
            if self._stop:
                raise _Cancelled
            q, u = inner_cb(t, q, u)
            now = perf_counter()
            if now - t_last[0] > self._dt_live:
                t_last[0] = now
                self.progress.emit(float(t), q.copy())
            return q, u

        system.step_callback = cb
        try:
            t0 = perf_counter()
            if self.solver is None:
                self.status.emit("creating Newton solver + JIT warm-up ...")
                solver = Newton(
                    system,
                    n_load_steps=self.n_load_steps,
                    options=self.options,
                    verbose=False,
                )
                solver._x0_init = solver.x[0].copy()
                solver.warmup_jax()
                self.status.emit(f"  warm-up done in {perf_counter() - t0:.1f} s")
            else:
                solver = self.solver
                solver.options = self.options
                solver.reset(x0=solver._x0_init, n_load_steps=self.n_load_steps)

            self.status.emit(f"solving {self.n_load_steps} load steps ...")
            t1 = perf_counter()
            sol = solver.solve()
            self.status.emit(f"  solve done in {perf_counter() - t1:.2f} s")
            self.finished.emit(sol, solver)
        except _Cancelled:
            self.failed.emit("stopped by user")
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            if original_cb is None:
                del system.step_callback
            else:
                system.step_callback = original_cb


# ====================================================================== #
# small widget helpers
# ====================================================================== #
def _editor_for(default):
    """Return (widget, getter) for a keyword default, or None if unsupported."""
    if isinstance(default, bool):
        w = QtWidgets.QCheckBox()
        w.setChecked(default)
        return w, w.isChecked
    if isinstance(default, int):
        w = QtWidgets.QSpinBox()
        w.setRange(-(10**9), 10**9)
        w.setValue(default)
        return w, w.value
    if isinstance(default, float):
        w = QtWidgets.QLineEdit(repr(default))
        return w, lambda: float(w.text())
    if isinstance(default, str):
        w = QtWidgets.QLineEdit(default)
        return w, w.text
    try:  # tuples, lists, None ... anything with a literal repr
        if ast.literal_eval(repr(default)) == default:
            w = QtWidgets.QLineEdit(repr(default))
            return w, lambda: ast.literal_eval(w.text())
    except Exception:
        pass
    return None


def _float_item(x):
    it = QtWidgets.QTableWidgetItem(f"{x:.6g}")
    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
    return it


def _readonly_item(text):
    it = QtWidgets.QTableWidgetItem(text)
    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
    return it


def _table_column(table, col):
    return np.array([float(table.item(r, col).text()) for r in range(table.rowCount())])


def _color_icon(rgb, size=12):
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtGui.QColor.fromRgbF(*rgb))
    return QtGui.QIcon(pix)


def _actor_source(actor):
    """Short description of what an actor draws: the class of the algorithm
    feeding its mapper (e.g. vtkTubeFilter), else of its input data."""
    mapper = actor.GetMapper()
    if mapper is None:
        return ""
    if mapper.GetNumberOfInputConnections(0):
        producer = mapper.GetInputConnection(0, 0).GetProducer()
        name = producer.GetClassName()
        if name != "vtkTrivialProducer":
            return name
    data = mapper.GetInputDataObject(0, 0)
    return data.GetClassName() if data is not None else ""


def tau_eval(curves, t):
    """Inputs at load factor t: per input, linear interpolation of its knots.

    curves: one (k_i, 2) array per input, rows (t, value), t increasing.
    """
    return np.array([np.interp(t, c[:, 0], c[:, 1]) for c in curves], dtype=float)


def fit_y_range(viewbox, ys):
    """Y axis of an input plot: auto range, except for flat curves (all values
    equal, e.g. all 0): value - 1 .. value + 1 instead of a microscopic range."""
    ys = np.concatenate([np.ravel(y) for y in ys]) if len(ys) else np.zeros(0)
    if len(ys) and np.ptp(ys) <= 1e-12 * max(1.0, np.abs(ys).max()):
        c = float(ys[0])
        viewbox.setYRange(c - 1.0, c + 1.0, padding=0)  # also stops auto range
    else:
        viewbox.enableAutoRange(axis=pg.ViewBox.YAxis)


def rod_xi_of_point(rod, q, point):
    """ξ of the centerline point of `rod` closest to `point` (state q)."""
    r = q[rod.qDOF].reshape(rod.nnode, 7)[:, :3]  # nodal positions
    best = (np.inf, 0.0, None)
    for i in range(len(r) - 1):
        a, b = r[i], r[i + 1]
        ab = b - a
        s = np.clip(np.dot(point - a, ab) / max(np.dot(ab, ab), 1e-300), 0.0, 1.0)
        p = a + s * ab
        d = np.linalg.norm(point - p)
        if d < best[0]:
            best = (d, (i + s) / (len(r) - 1), p)
    return best[1], best[2]


# ====================================================================== #
# dialog to add / edit a GUI contribution
# ====================================================================== #
class SpecDialog(QtWidgets.QDialog):
    """Non-modal, so the 3D view stays usable for picking while it is open."""

    def __init__(self, studio, type_name, item=None):
        super().__init__(studio)
        self.studio = studio
        self.spec = CONTR_SPECS[type_name]
        self.old_item = item
        self.setWindowTitle(("Edit " if item else "Add ") + type_name)
        self.setModal(False)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)

        values = dict(item.params) if item else default_params(type_name)
        types = studio.ref_types_for(item)

        form = QtWidgets.QFormLayout(self)
        self.name_edit = QtWidgets.QLineEdit(
            item.name if item else studio.unique_name(self.spec.prefix)
        )
        form.addRow("name", self.name_edit)

        self.getters, self.setters = {}, {}
        self.ref_names = {}  # "ref" param -> names offered in its combo box
        for key, d in self.spec.params.items():
            w, get, set_ = self._make_editor(key, d, values[key], types)
            self.getters[key], self.setters[key] = get, set_
            if d.kind == "curve2":  # plots: full width, title above
                title = QtWidgets.QLabel(d.label or key)
                title.setToolTip(d.tip)
                form.addRow(title)
                form.addRow(w)
                continue
            row = QtWidgets.QHBoxLayout()
            row.addWidget(w, stretch=1)
            if d.pick:
                b = QtWidgets.QToolButton()
                b.setText("⌖")
                b.setToolTip(
                    {
                        "xi": "pick a point on the rod in the 3D view",
                        "point": "pick a point in the 3D view",
                        "contr": "pick a contribution in the 3D view",
                    }[d.pick]
                )
                b.clicked.connect(lambda _=False, k=key: self._start_pick(k))
                row.addWidget(b)
            label = QtWidgets.QLabel(d.label or key)
            if d.tip:
                label.setToolTip(d.tip)
                w.setToolTip(d.tip)
            form.addRow(label, row)

        self.hint = QtWidgets.QLabel("")
        self.hint.setStyleSheet("color: #c0f;")
        form.addRow(self.hint)
        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        btns.accepted.connect(self._ok)
        btns.rejected.connect(self.close)
        form.addRow(btns)

    def _make_editor(self, key, d, value, types):
        if d.kind == "int":
            w = QtWidgets.QSpinBox()
            w.setRange(0, 10**6)
            w.setValue(int(value))
            return w, w.value, lambda x: w.setValue(int(x))
        if d.kind == "float":
            w = QtWidgets.QLineEdit(f"{value:.6g}")
            return w, lambda: float(w.text()), lambda x: w.setText(f"{x:.6g}")
        if d.kind == "vec3":
            w = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            eds = [QtWidgets.QLineEdit(f"{x:.6g}") for x in value]
            for e in eds:
                h.addWidget(e)
            get = lambda: tuple(float(e.text()) for e in eds)

            def set_(x):
                for e, xi in zip(eds, x):
                    e.setText(f"{xi:.6g}")

            return w, get, set_
        if d.kind == "ref":
            w = QtWidgets.QComboBox()
            names = [n for n, t in types.items() if d.accepts(t)]
            self.ref_names[key] = names  # what a ⌖ pick may choose
            w.addItems(names)
            if value in names:
                w.setCurrentText(value)
            return w, w.currentText, w.setCurrentText
        if d.kind == "curve2":
            return self._curve2_editor(d, value)
        raise ValueError(d.kind)

    def _curve2_editor(self, d, value):
        """Two curves over xi on shared knots (DualCurvePanel), in the form."""
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        status = QtWidgets.QLabel()  # the point changed last
        panel = DualCurvePanel(value, d.ylabels, status.setText)
        panel.setMinimumHeight(420)
        v.addWidget(panel, stretch=1)
        v.addWidget(status)

        def set_(x):
            panel.knots = np.array(x, float)
            panel.refresh()

        # stored as tuples: immutable, the item never shares the panel's array
        return w, lambda: tuple(map(tuple, panel.knots.tolist())), set_

    # ---- picking ----
    def _start_pick(self, key):
        d = self.spec.params[key]
        rod_name = self.getters[d.pick_rod]() if d.pick == "xi" else None
        if d.pick == "xi" and self.studio.types().get(rod_name) != "DiscreteRod":
            self.hint.setText(f"'{d.label}': select a rod first")
            return
        self.hint.setText(
            f"click in the 3D view to set '{d.label or key}'  (Esc cancels)"
        )
        allowed = set(self.ref_names.get(key, ()))
        self.studio.request_pick(
            d.pick,
            rod_name,
            lambda c: c.name in allowed,
            lambda v, k=key: self._picked(k, v),
        )

    def _picked(self, key, value):
        if value is None:
            self.hint.setText("pick cancelled")
            return
        self.setters[key](value)
        self.hint.setText("")

    # ---- commit ----
    def _ok(self):
        try:
            name = self.name_edit.text().strip()
            params = {k: get() for k, get in self.getters.items()}
            self.studio.validate_item(self.spec, name, params, self.old_item)
        except Exception as e:
            self.hint.setText(str(e))
            return
        self.close()
        self.studio.commit_item(self.old_item, Item(self.spec.type_name, name, params))

    def closeEvent(self, ev):
        self.studio.cancel_pick(silent=True)
        self.studio.set_marker(None)
        super().closeEvent(ev)


class _KnotItem(pg.ScatterPlotItem):
    """Scatter points that can be dragged with the left mouse button.

    on_drag(index, x, y) is called while dragging (the owner decides what may
    move and redraws the points); on_menu(index, screen_pos) on a right click
    on a point (instead of the view's context menu).
    """

    def __init__(self, on_drag, on_menu, on_finish=None, **kwargs):
        super().__init__(**kwargs)
        self._on_drag = on_drag
        self._on_menu = on_menu
        self._on_finish = on_finish  # after a drag (default: y auto range)
        self._idx = None

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.RightButton:
            pts = self.pointsAt(ev.pos())
            if len(pts):
                ev.accept()
                self._on_menu(pts[0].index(), ev.screenPos())
                return
        super().mouseClickEvent(ev)

    def mouseDragEvent(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            ev.ignore()
            return
        vb = self.getViewBox()
        if ev.isStart():
            pts = self.pointsAt(ev.buttonDownPos())
            if len(pts) == 0:
                ev.ignore()  # not on a point: let the view pan
                return
            self._idx = pts[0].index()
            vb.disableAutoRange()  # a rescaling view would run away from the mouse
        if self._idx is None:
            ev.ignore()
            return
        ev.accept()
        self._on_drag(self._idx, float(ev.pos().x()), float(ev.pos().y()))
        if ev.isFinish():
            self._idx = None
            if self._on_finish is not None:
                self._on_finish()
            else:
                vb.enableAutoRange(axis=pg.ViewBox.YAxis)


class KnotCurvePanel(QtWidgets.QWidget):
    """Editable piecewise linear curves y_k(x), x in [0, 1], in one plot.

    Each curve is a (k, 2) array of knots, rows (x, y), read with get(k) and
    replaced with set(k, array):
      * drag a knot (inner knots also left / right, between their neighbours;
        the first and last knot stay at x = 0 and x = 1),
      * double-click a knot to type its x (inner knots) and y,
      * double-click on a curve to add a knot there,
      * right-click a knot: edit / delete (inner knots only).
    on_edited() after every change; status(text) shows what was changed.
    Used for the inputs tau(t) (TauCurvePanel) and for curves of a
    contribution's parameters (e.g. the tendon routing over xi).
    """

    KNOT_STYLE = dict(size=11, brush=pg.mkBrush(220, 30, 30), pen=pg.mkPen(120, 0, 0))
    HIT_PX = 8  # double-click: max. distance to a curve in pixels
    MIN_DX = 1e-3  # min. distance in x between neighbouring knots

    def __init__(
        self,
        get,
        set_,
        names,
        status,
        on_edited,
        title="",
        xlabel="x",
        ylabel="y",
        parent=None,
    ):
        super().__init__(parent)
        self._get, self._set = get, set_
        self.names = list(names)
        self.n = len(self.names)
        self._status = status
        self._on_edited = on_edited
        self.xlabel, self.ylabel = xlabel, ylabel

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget()
        self.plot.setTitle(title)
        self.plot.setLabel("bottom", xlabel)
        self.plot.setLabel("left", ylabel)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setMouseEnabled(x=False, y=True)
        self.plot.setXRange(0.0, 1.0, padding=0.05)
        self.plot.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis)
        if self.n > 1:
            self.plot.addLegend()
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        v.addWidget(self.plot, stretch=1)

        self.lines, self.knots = [], []
        for k in range(self.n):
            pen = pg.mkPen(COLORS[k % len(COLORS)], width=2)
            line = self.plot.plot([], [], pen=pen, name=self.names[k])
            knots = _KnotItem(
                lambda j, x, y, k=k: self._dragged(k, j, x, y),
                lambda j, pos, k=k: self._knot_menu(k, j, pos),
                self._fit_y,
                **self.KNOT_STYLE,
            )
            self.plot.addItem(knots)
            self.lines.append(line)
            self.knots.append(knots)
        # e.g. load factor of the frame shown while replaying (hidden otherwise)
        self.t_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen((128, 128, 128), width=1, style=QtCore.Qt.DashLine),
        )
        self.t_line.setVisible(False)
        self.plot.addItem(self.t_line, ignoreBounds=True)
        self.refresh()

    def set_time(self, t):
        """Mark x = t with a dashed line (None: no mark)."""
        self.t_line.setVisible(t is not None)
        if t is not None:
            self.t_line.setValue(t)

    def refresh(self):
        """Redraw all curves from get(k)."""
        for k in range(self.n):
            c = self._get(k)
            self.lines[k].setData(c[:, 0], c[:, 1])
            self.knots[k].setData(x=c[:, 0], y=c[:, 1], **self.KNOT_STYLE)
        if not any(kn._idx is not None for kn in self.knots):  # not while dragging
            self._fit_y()

    def _fit_y(self):
        fit_y_range(self.plot.getViewBox(), [self._get(k)[:, 1] for k in range(self.n)])

    def _changed(self, k, j):
        c = self._get(k)
        self._status(
            f"{self.names[k]}:  {self.xlabel} = {c[j, 0]:.4g},  "
            f"{self.ylabel} = {c[j, 1]:.6g}"
        )
        self.refresh()
        self._on_edited()

    def _dragged(self, k, j, x, y):
        c = self._get(k)
        if 0 < j < len(c) - 1:  # inner knot: x between its neighbours
            c[j, 0] = min(max(x, c[j - 1, 0] + self.MIN_DX), c[j + 1, 0] - self.MIN_DX)
        c[j, 1] = y
        self._changed(k, j)

    def _knot_menu(self, k, j, screen_pos):
        # deferred: no menu loop inside the scene's mouse handling
        QtCore.QTimer.singleShot(0, lambda: self._show_knot_menu(k, j, screen_pos))

    def _show_knot_menu(self, k, j, screen_pos):
        c = self._get(k)
        menu = QtWidgets.QMenu(self)
        menu.addAction("Edit point…", lambda: self._edit_knot(k, j))
        act = menu.addAction("Delete point", lambda: self._delete_knot(k, j))
        if not 0 < j < len(c) - 1:
            act.setEnabled(False)
            act.setText("Delete point (not the first / last)")
        menu.exec(QtCore.QPoint(int(screen_pos.x()), int(screen_pos.y())))

    def _delete_knot(self, k, j):
        c = self._get(k)
        if 0 < j < len(c) - 1:
            self._set(k, np.delete(c, j, axis=0))
            self._status(
                f"{self.names[k]}: point at {self.xlabel} = {c[j, 0]:.4g} deleted"
            )
            self.refresh()
            self._on_edited()

    # ---- double-click: edit a knot / add a knot ----
    def _on_click(self, ev):
        if not ev.double() or ev.button() != QtCore.Qt.LeftButton:
            return
        pos = ev.scenePos()
        for k, item in enumerate(self.knots):  # on a knot?
            pts = item.pointsAt(item.mapFromScene(pos))
            if len(pts):
                ev.accept()
                # deferred: no modal dialog inside the scene's mouse handling
                j = pts[0].index()
                QtCore.QTimer.singleShot(0, lambda k=k, j=j: self._edit_knot(k, j))
                return
        vb = self.plot.getViewBox()
        x = vb.mapSceneToView(pos).x()
        best = None  # (distance in px, k)
        for k in range(self.n):
            c = self._get(k)
            if not c[0, 0] < x < c[-1, 0]:
                continue
            on_curve = vb.mapViewToScene(
                QtCore.QPointF(x, np.interp(x, c[:, 0], c[:, 1]))
            )
            dist = abs(on_curve.y() - pos.y())
            if dist <= self.HIT_PX and (best is None or dist < best[0]):
                best = (dist, k)
        if best is not None:
            ev.accept()
            self._add_knot(best[1], x)

    def _add_knot(self, k, x):
        """New knot on curve k at x, on the line (the curve does not change)."""
        c = self._get(k)
        if np.any(np.isclose(c[:, 0], x, atol=1e-9)):
            return
        y = np.interp(x, c[:, 0], c[:, 1])
        j = int(np.searchsorted(c[:, 0], x))
        self._set(k, np.insert(c, j, [x, y], axis=0))
        self._changed(k, j)

    def _edit_knot(self, k, j):
        """Type x and y of a knot; x only for inner knots, between the
        neighbours (the first / last knot stays at x = 0 / x = 1)."""
        c = self._get(k)
        inner = 0 < j < len(c) - 1
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Edit point")
        form = QtWidgets.QFormLayout(dlg)
        form.addRow(QtWidgets.QLabel(self.names[k]))
        x_edit = QtWidgets.QDoubleSpinBox()
        x_edit.setDecimals(4)
        if inner:
            x_edit.setRange(c[j - 1, 0] + self.MIN_DX, c[j + 1, 0] - self.MIN_DX)
            x_edit.setSingleStep(0.01)
        else:
            x_edit.setRange(c[j, 0], c[j, 0])
            x_edit.setEnabled(False)
            x_edit.setToolTip(
                f"the first / last point stays at {self.xlabel} = 0 / {self.xlabel} = 1"
            )
        x_edit.setValue(c[j, 0])
        y_edit = QtWidgets.QDoubleSpinBox()
        y_edit.setDecimals(6)
        y_edit.setRange(-1e12, 1e12)
        y_edit.setSingleStep(0.1)
        y_edit.setValue(c[j, 1])
        form.addRow(self.xlabel, x_edit)
        form.addRow(self.ylabel, y_edit)
        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        (x_edit if inner else y_edit).setFocus()
        if dlg.exec() == QtWidgets.QDialog.Accepted and self._get(k) is c:
            # (curve not replaced meanwhile, e.g. by a rebuild)
            if inner:
                c[j, 0] = x_edit.value()
            c[j, 1] = y_edit.value()
            self._changed(k, j)


class DualCurvePanel(QtWidgets.QWidget):
    """Two piecewise linear curves y1(x), y2(x) on shared knots (one-to-one):
    rows (x, y1, y2), x increasing anywhere in [0, 1] (the axis shows all of
    [0, 1]; the curves span from the first to the last knot). Two plots one
    above the other, x linked: y1 on top (red), y2 below (blue).

      * drag a point: its x and y (the point in the other plot follows in x),
      * double-click a point (in either plot): type x, y1, y2,
      * double-click on a curve: add a knot there (on both curves),
      * right-click a point: edit / delete (while more than 2 points).
    The knots are edited in place in .knots; status(text) shows the change.
    """

    KNOT = 11
    HIT_PX = 8
    MIN_DX = 1e-3
    STYLE = (  # (line, knot brush, knot pen) for y1, y2
        ((220, 30, 30), (220, 30, 30), (120, 0, 0)),
        ((30, 90, 220), (30, 90, 220), (0, 30, 120)),
    )

    def __init__(self, knots, labels, status, xlabel="xi", parent=None):
        super().__init__(parent)
        self.knots = np.array(knots, float)  # (k, 3): x, y1, y2
        self.labels = list(labels)
        self.xlabel = xlabel
        self._status = status

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self.plots = []
        for i, (lc, _, _) in enumerate(self.STYLE):
            plot = pg.PlotWidget()
            pi = plot.getPlotItem()
            pi.showGrid(x=True, y=True, alpha=0.3)
            pi.setMouseEnabled(x=False, y=False)
            pi.setXRange(0.0, 1.0, padding=0.05)
            pi.hideButtons()
            pi.getAxis("left").enableAutoSIPrefix(False)  # 0.008, not 8 (x 1e-3)
            pi.getAxis("left").setWidth(70)  # same width: the x axes line up
            pi.setLabel("left", self.labels[i], color=pg.mkColor(*lc).name())
            if i == 1:
                pi.setLabel("bottom", xlabel)
                pi.setXLink(self.plots[0].getPlotItem())
            plot.scene().sigMouseClicked.connect(
                lambda ev, i=i: self._on_click(ev, i)
            )
            v.addWidget(plot, stretch=1)
            self.plots.append(plot)
        self.vbs = tuple(p.getPlotItem().vb for p in self.plots)

        self.lines, self.items = [], []
        for i, vb in enumerate(self.vbs):
            lc, brush, pen = self.STYLE[i]
            line = pg.PlotDataItem([], [], pen=pg.mkPen(lc, width=2))
            knots = _KnotItem(
                lambda j, x, y, i=i: self._dragged(i, j, x, y),
                lambda j, pos: self._knot_menu(j, pos),
                self._fit_y,
                size=self.KNOT,
                brush=pg.mkBrush(*brush),
                pen=pg.mkPen(*pen),
            )
            vb.addItem(line)
            vb.addItem(knots)
            self.lines.append(line)
            self.items.append(knots)
        self.refresh()

    def refresh(self):
        c = self.knots
        for i in range(2):
            lc, brush, pen = self.STYLE[i]
            self.lines[i].setData(c[:, 0], c[:, 1 + i])
            self.items[i].setData(
                x=c[:, 0],
                y=c[:, 1 + i],
                size=self.KNOT,
                brush=pg.mkBrush(*brush),
                pen=pg.mkPen(*pen),
            )
        if not any(kn._idx is not None for kn in self.items):  # not while dragging
            self._fit_y()

    def _fit_y(self):
        for i, vb in enumerate(self.vbs):
            y = self.knots[:, 1 + i]
            lo, hi = float(y.min()), float(y.max())
            if hi - lo <= 1e-12 * max(1.0, abs(hi)):  # flat: a range around it
                h = 0.5 * abs(lo) if lo != 0.0 else 1.0
                lo, hi = lo - h, hi + h
            vb.setYRange(lo, hi, padding=0.1)

    def _changed(self, j):
        x, y1, y2 = self.knots[j]
        self._status(
            f"{self.xlabel} = {x:.4g},  {self.labels[0]} = {y1:.6g},"
            f"  {self.labels[1]} = {y2:.6g}"
        )
        self.refresh()

    def _dragged(self, i, j, x, y):
        c = self.knots
        lo, hi = self._x_bounds(j)
        c[j, 0] = min(max(x, lo), hi)
        c[j, 1 + i] = y
        self._changed(j)

    def _x_bounds(self, j):
        """Allowed x of knot j: inside [0, 1], between its neighbours."""
        c = self.knots
        lo = c[j - 1, 0] + self.MIN_DX if j > 0 else 0.0
        hi = c[j + 1, 0] - self.MIN_DX if j < len(c) - 1 else 1.0
        return lo, hi

    def _knot_menu(self, j, screen_pos):
        QtCore.QTimer.singleShot(0, lambda: self._show_knot_menu(j, screen_pos))

    def _show_knot_menu(self, j, screen_pos):
        menu = QtWidgets.QMenu(self)
        menu.addAction("Edit point…", lambda: self._edit_knot(j))
        act = menu.addAction("Delete point", lambda: self._delete_knot(j))
        if len(self.knots) <= 2:
            act.setEnabled(False)
            act.setText("Delete point (2 points needed)")
        menu.exec(QtCore.QPoint(int(screen_pos.x()), int(screen_pos.y())))

    def _delete_knot(self, j):
        if len(self.knots) > 2:
            x = self.knots[j, 0]
            self.knots = np.delete(self.knots, j, axis=0)
            self._status(f"point at {self.xlabel} = {x:.4g} deleted")
            self.refresh()

    def _on_click(self, ev, i):
        """Double-click in plot i: on a point -> edit it, on the curve -> add."""
        if not ev.double() or ev.button() != QtCore.Qt.LeftButton:
            return
        pos = ev.scenePos()
        item, vb, c = self.items[i], self.vbs[i], self.knots
        pts = item.pointsAt(item.mapFromScene(pos))
        if len(pts):
            ev.accept()
            j = pts[0].index()
            QtCore.QTimer.singleShot(0, lambda: self._edit_knot(j))
            return
        x = vb.mapSceneToView(pos).x()
        if not c[0, 0] < x < c[-1, 0]:
            return
        on_curve = vb.mapViewToScene(
            QtCore.QPointF(x, np.interp(x, c[:, 0], c[:, 1 + i]))
        )
        if abs(on_curve.y() - pos.y()) <= self.HIT_PX:
            ev.accept()
            self._add_knot(x)

    def _add_knot(self, x):
        """New knot at x on both curves (the curves do not change)."""
        c = self.knots
        if np.any(np.isclose(c[:, 0], x, atol=1e-9)):
            return
        row = [x, np.interp(x, c[:, 0], c[:, 1]), np.interp(x, c[:, 0], c[:, 2])]
        j = int(np.searchsorted(c[:, 0], x))
        self.knots = np.insert(c, j, row, axis=0)
        self._changed(j)

    def _edit_knot(self, j):
        """Type x, y1 and y2 of knot j."""
        c = self.knots
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Edit point")
        form = QtWidgets.QFormLayout(dlg)
        x_edit = QtWidgets.QDoubleSpinBox()
        x_edit.setDecimals(4)
        x_edit.setRange(*self._x_bounds(j))
        x_edit.setSingleStep(0.01)
        x_edit.setValue(c[j, 0])
        form.addRow(self.xlabel, x_edit)
        y_edits = []
        for i in range(2):
            e = QtWidgets.QDoubleSpinBox()
            e.setDecimals(6)
            e.setRange(-1e12, 1e12)
            e.setSingleStep(0.001 if i == 0 else 1.0)
            e.setValue(c[j, 1 + i])
            form.addRow(self.labels[i], e)
            y_edits.append(e)
        btns = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        x_edit.setFocus()
        accepted = dlg.exec() == QtWidgets.QDialog.Accepted
        # (macOS activates the main window after a modal dialog: the window
        # of this panel, e.g. a non-modal dialog, would end up behind it)
        self.window().raise_()
        self.window().activateWindow()
        if accepted and self.knots is c:
            c[j, 0] = x_edit.value()
            for i, e in enumerate(y_edits):
                c[j, 1 + i] = e.value()
            self._changed(j)


class TauCurvePanel(KnotCurvePanel):
    """The input curves tau_k(t) of one contribution (one curve per tau
    component), edited in place in studio.tau_curves."""

    def __init__(self, studio, contr, status, parent=None):
        dofs = [int(d) for d in np.atleast_1d(contr.tauDOF)]
        names = [contr.name] if len(dofs) == 1 else [
            f"{contr.name}[{k}]" for k in range(len(dofs))
        ]

        def set_(k, c):
            studio.tau_curves[dofs[k]] = c

        super().__init__(
            lambda k: studio.tau_curves[dofs[k]],  # looked up anew: list replaced
            set_,
            names,
            status,
            lambda: studio._on_tau_edited(self),
            title=contr.name,
            xlabel="t",
            ylabel="tau",
            parent=parent,
        )
        self.studio, self.contr, self.dofs = studio, contr, dofs


class InputsWindow(QtWidgets.QWidget):
    """All control inputs: checkable list of the contributions with ntau > 0
    on the left, the curves of the checked ones tiled on the right (at most
    MAX_PLOTS). Top-level, non-modal; closing only hides it (checks are kept).
    """

    MAX_PLOTS = 10

    def __init__(self, studio):
        super().__init__(studio, QtCore.Qt.Window)
        self.studio = studio
        self.setWindowTitle("Inputs tau(t)")
        self.resize(1400, 850)
        self.panels = {}  # contribution name -> TauCurvePanel
        self._locked = False

        v = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.count_label = QtWidgets.QLabel()
        lv.addWidget(self.count_label)
        self.list = QtWidgets.QListWidget()
        self.list.setToolTip(f"check to show the curves (at most {self.MAX_PLOTS})")
        self.list.itemChanged.connect(self._on_item_changed)
        lv.addWidget(self.list, stretch=1)
        h = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("None")
        b.setToolTip("uncheck all")
        b.clicked.connect(lambda: self.set_checked([]))
        h.addWidget(b)
        h.addStretch(1)
        lv.addLayout(h)
        split.addWidget(left)

        self.grid_host = QtWidgets.QWidget()
        self.grid = QtWidgets.QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QtWidgets.QLabel("check contributions on the left")
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        split.addWidget(self.grid_host)
        split.setStretchFactor(1, 1)
        split.setSizes([220, 1180])
        v.addWidget(split, stretch=1)

        self.status = QtWidgets.QLabel()  # what was edited last
        self.status.setWordWrap(True)
        v.addWidget(self.status)

    # ---- contributions ----
    def set_contributions(self, contrs):
        """New list (after a build); checks are kept by name, curves redrawn."""
        checked = self.checked_names()
        self.list.blockSignals(True)
        self.list.clear()
        for c in contrs:
            it = QtWidgets.QListWidgetItem(f"{c.name}  ({c.ntau})")
            it.setData(QtCore.Qt.UserRole, c)
            it.setToolTip(type(c).__name__)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(
                QtCore.Qt.Checked if c.name in checked else QtCore.Qt.Unchecked
            )
            self.list.addItem(it)
        self.list.blockSignals(False)
        for panel in self.panels.values():  # contributions were re-created
            panel.deleteLater()
        self.panels = {}
        self._layout_plots()

    def _items(self):
        return [self.list.item(i) for i in range(self.list.count())]

    def checked_names(self):
        return [
            it.data(QtCore.Qt.UserRole).name
            for it in self._items()
            if it.checkState() == QtCore.Qt.Checked
        ]

    def set_checked(self, names):
        self.list.blockSignals(True)
        for it in self._items():
            on = it.data(QtCore.Qt.UserRole).name in names
            it.setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.list.blockSignals(False)
        self._layout_plots()

    def show_contr(self, contr):
        """Check `contr` (if there is room) and bring the window to the front."""
        names = self.checked_names()
        if contr.name not in names:
            if len(names) >= self.MAX_PLOTS:
                self.status.setText(
                    f"at most {self.MAX_PLOTS} plots: uncheck one to show '{contr.name}'"
                )
            else:
                self.set_checked(names + [contr.name])
        self.show()
        self.raise_()
        self.activateWindow()

    def _on_item_changed(self, item):
        if (
            item.checkState() == QtCore.Qt.Checked
            and len(self.checked_names()) > self.MAX_PLOTS
        ):
            self.list.blockSignals(True)
            item.setCheckState(QtCore.Qt.Unchecked)
            self.list.blockSignals(False)
            self.status.setText(f"at most {self.MAX_PLOTS} plots: uncheck one first")
            return
        self._layout_plots()

    # ---- tiles ----
    def _layout_plots(self):
        """Tile the plots of the checked contributions (list order)."""
        while self.grid.count():
            self.grid.takeAt(0)  # panels are kept, only the layout is rebuilt
        checked = [
            it.data(QtCore.Qt.UserRole)
            for it in self._items()
            if it.checkState() == QtCore.Qt.Checked
        ]
        names = {c.name for c in checked}
        for name in [n for n in self.panels if n not in names]:
            self.panels.pop(name).deleteLater()
        n = len(checked)
        self.count_label.setText(f"{n} / {self.MAX_PLOTS} shown")
        self.placeholder.setVisible(n == 0)
        if n == 0:
            self.grid.addWidget(self.placeholder, 0, 0)
            return
        cols = int(np.ceil(np.sqrt(n)))  # 1, 2x2, 3x3, 4 columns for 10
        for i, contr in enumerate(checked):
            panel = self.panels.get(contr.name)
            if panel is None:
                panel = TauCurvePanel(
                    self.studio, contr, self.status.setText, self.grid_host
                )
                panel.setEnabled(not self._locked)
                self.panels[contr.name] = panel
            self.grid.addWidget(panel, i // cols, i % cols)
            panel.show()
        # the grid never shrinks its row / column count: unused ones get no space
        rows = int(np.ceil(n / cols))
        for r in range(self.grid.rowCount()):
            self.grid.setRowStretch(r, 1 if r < rows else 0)
        for c in range(self.grid.columnCount()):
            self.grid.setColumnStretch(c, 1 if c < cols else 0)

    def refresh(self):
        for panel in self.panels.values():
            panel.refresh()

    def set_locked(self, locked):
        """While solving: curves read-only (checking stays possible)."""
        self._locked = locked
        for panel in self.panels.values():
            panel.setEnabled(not locked)


class InputsDockView(QtWidgets.QWidget):
    """Editable input curves of all contributions with ntau > 0 (below the
    3D view): plots side by side, scrolling horizontally. The mouse wheel
    scrolls the row (no zoom); editing as in TauCurvePanel.
    """

    PLOT_WIDTH = 320

    def __init__(self, studio, parent=None):
        super().__init__(parent)
        self.studio = studio
        self.panels = []
        self._locked = False
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        h = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel()  # what was edited last
        h.addWidget(self.status, stretch=1)
        b = QtWidgets.QPushButton("Large view…")
        b.setToolTip("open the curves in a separate window (tiled, up to 10)")
        b.clicked.connect(lambda: studio.open_inputs_window())
        h.addWidget(b)
        v.addLayout(h)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        v.addWidget(self.scroll, stretch=1)
        self.set_contributions([])

    def set_contributions(self, contrs):
        """One editable plot per contribution (after every build)."""
        self.status.clear()  # the last edit message referred to the old curves
        host = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        self.panels = []
        if not contrs:
            row.addWidget(
                QtWidgets.QLabel("the model has no inputs"),
                alignment=QtCore.Qt.AlignCenter,
            )
        for contr in contrs:
            panel = TauCurvePanel(self.studio, contr, self.status.setText, host)
            panel.setFixedWidth(self.PLOT_WIDTH)
            panel.setEnabled(not self._locked)
            panel.plot.viewport().installEventFilter(self)  # wheel -> scroll the row
            row.addWidget(panel)
            self.panels.append(panel)
        row.addStretch(1)
        self.scroll.setWidget(host)  # deletes the old host and its panels

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel:
            QtWidgets.QApplication.sendEvent(self.scroll.horizontalScrollBar(), ev)
            return True
        return False

    def refresh(self):
        for panel in self.panels:
            panel.refresh()

    def set_locked(self, locked):
        self._locked = locked
        for panel in self.panels:
            panel.setEnabled(not locked)


class RunInputsView(QtWidgets.QWidget):
    """Read-only input curves of a stored run: one plot per contribution with
    ntau > 0, side by side, scrolling horizontally. A dashed vertical line
    marks the load factor of the frame shown in the 3D view.
    """

    PLOT_WIDTH = 320
    KNOT_STYLE = dict(size=7, brush=pg.mkBrush(220, 30, 30), pen=pg.mkPen(120, 0, 0))

    def __init__(self, parent=None):
        super().__init__(parent)
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        v.addWidget(self.scroll, stretch=1)
        self._plots = []  # PlotWidgets
        self._t_lines = []  # one vertical line per plot
        self.set_run(None)

    def set_run(self, run):
        """Show the inputs of `run` (None: nothing)."""
        self._plots, self._t_lines = [], []
        host = QtWidgets.QWidget()
        col = QtWidgets.QHBoxLayout(host)  # plots side by side
        col.setContentsMargins(0, 0, 0, 0)
        if run is None:
            col.addWidget(
                QtWidgets.QLabel("no run selected"), alignment=QtCore.Qt.AlignCenter
            )
            self.scroll.setWidget(host)
            return
        curves = run["tau_curves"]
        contrs = [c for c in run["system"].contributions if getattr(c, "ntau", 0)]
        if not contrs:
            col.addWidget(
                QtWidgets.QLabel("this run has no inputs"),
                alignment=QtCore.Qt.AlignCenter,
            )
        for contr in contrs:
            dofs = [int(d) for d in np.atleast_1d(contr.tauDOF)]
            plot = pg.PlotWidget()
            plot.setFixedWidth(self.PLOT_WIDTH)
            plot.setTitle(contr.name)
            plot.setLabel("bottom", "t")
            plot.setLabel("left", "tau")
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.setMouseEnabled(x=False, y=False)  # read-only, wheel scrolls the row
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setXRange(0.0, 1.0, padding=0.05)
            if len(dofs) > 1:
                plot.addLegend()
            for k, dof in enumerate(dofs):
                c = curves[dof]
                name = contr.name if len(dofs) == 1 else f"{contr.name}[{k}]"
                plot.plot(
                    c[:, 0],
                    c[:, 1],
                    pen=pg.mkPen(COLORS[k % len(COLORS)], width=2),
                    name=name,
                )
                plot.addItem(
                    pg.ScatterPlotItem(x=c[:, 0], y=c[:, 1], **self.KNOT_STYLE)
                )
            fit_y_range(plot.getViewBox(), [curves[d][:, 1] for d in dofs])
            line = pg.InfiniteLine(
                angle=90,
                movable=False,
                pen=pg.mkPen((128, 128, 128), width=1, style=QtCore.Qt.DashLine),
            )
            plot.addItem(line, ignoreBounds=True)
            plot.viewport().installEventFilter(self)  # wheel -> scroll the list
            col.addWidget(plot)
            self._plots.append(plot)
            self._t_lines.append(line)
        col.addStretch(1)
        self.scroll.setWidget(host)

    def set_time(self, t):
        for line in self._t_lines:
            line.setValue(t)

    def eventFilter(self, obj, ev):
        # a plot would take the wheel (even with zoom off): scroll the list
        if ev.type() == QtCore.QEvent.Wheel:
            QtWidgets.QApplication.sendEvent(self.scroll.horizontalScrollBar(), ev)
            return True
        return False


class InputsPanel(QtWidgets.QStackedWidget):
    """Below the 3D view: the inputs, one page.

    Shows the editable curves (InputsDockView): the inputs of the next Run,
    and while replaying a run of the current model that run's inputs (loaded
    into the editor). Editing a curve while replaying ends the replay (back
    to preparing the next run, initial state shown). Only a run of an older
    model, whose inputs do not fit the editor, is shown read-only
    (RunInputsView).
    """

    EDIT, OLD_RUN = 0, 1

    def __init__(self, editor, viewer, parent=None):
        super().__init__(parent)
        self.addWidget(editor)  # EDIT
        self.addWidget(viewer)  # OLD_RUN
        self.setCurrentIndex(self.EDIT)


class _RunsTree(QtWidgets.QTreeWidget):
    """Runs list whose label column can be renamed by double-click only.

    Items are NOT editable by default: Qt enables the input method for an item
    view whenever the current item is editable, so clicking the list would talk
    to the macOS input method. On double-click in `rename_column` the item is
    made editable just for that edit and reset when the editor closes. The
    editor (a QLineEdit) has its own input-method support.
    """

    def __init__(self, rename_column=1, parent=None):
        super().__init__(parent)
        self._rename_column = rename_column
        self._editing_item = None
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.itemDoubleClicked.connect(self._start_rename)
        self.itemDelegate().closeEditor.connect(self._end_rename)

    def _set_editable(self, it, on):
        self.blockSignals(True)  # flag changes would emit itemChanged
        flags = it.flags()
        it.setFlags(
            flags | QtCore.Qt.ItemIsEditable
            if on
            else flags & ~QtCore.Qt.ItemIsEditable
        )
        self.blockSignals(False)

    def _start_rename(self, it, col):
        if col != self._rename_column:
            return
        self._set_editable(it, True)
        self._editing_item = it
        self.editItem(it, col)

    def _end_rename(self, *_):
        if self._editing_item is not None:
            self._set_editable(self._editing_item, False)
            self._editing_item = None
        self.setAttribute(QtCore.Qt.WA_InputMethodEnabled, False)


def empty_system():
    """build() used when the studio is started without a script.

    Not assembled: System.assemble() fails as long as no contribution has a
    mass matrix (cardillo), so the trivial state of the bare origin is set by
    hand. The first GUI contribution triggers a real assemble() in do_build.
    """
    system = System()
    system.q0 = np.zeros(0)
    system.u0 = np.zeros(0)
    return system


# ====================================================================== #
# main window
# ====================================================================== #
class Studio(QtWidgets.QMainWindow):
    PREPARE_ITEM = "(prepare)"  # run combo: no run loaded, next run's inputs

    def __init__(self, build=None, title="Cardillo studio", window_size=(1600, 950)):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(*window_size)

        # build=None: start from an empty System(), the model is made in the GUI
        self._from_script = build is not None
        self.build_fn = build if build is not None else empty_system
        self.system = None
        self.build_result = None
        self.solver = None  # cached Newton, dropped when the model is re-built
        self.solution = None
        self.frames = []
        # stored solver runs (replayable); each keeps the system it was computed with
        self.runs = []
        self.active_run = None
        self._tree_system = None  # system shown in the contribution list
        self._model_version = 0  # incremented whenever build() creates a new system
        self._run_counter = 0
        self._thread = None
        self._worker = None

        # hybrid mode: contributions added in the GUI on top of build()
        self.items = []  # list[contr_specs.Item], applied in this order
        self._base_types = {}  # name -> class name of contributions from build()
        self._build_params = {}

        # picking
        self._current_q = None  # state currently shown in the 3D view
        self._current_sol = None  # (t, q, u) of that state
        self._pick = None  # pending pick request
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.005)
        self._actor_syncing = False  # guard: actor list -> contribution list

        # control inputs: tau_i(t) = linear interpolation of the knots
        # tau_curves[i] ((k_i, 2) array, rows (t, value)); edited as curves
        # (InputsWindow), used by run_newton
        self.tau_curves = []
        self._tau_labels = []  # (contribution name, component) per tau DOF
        self._inputs_window = None  # created on first use
        # inputs edited but not yet used by a Run: a run selected for replay
        # replaces them only for the replay (kept in _tau_draft, restored by
        # "(prepare)" in the run combo)
        self._tau_dirty = False
        self._tau_draft = None

        self.scene = Scene(None)
        self.view = VTKView(self.scene, self)
        self.view.clicked.connect(self._on_view_clicked)
        esc = QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Escape), self)
        esc.setContext(QtCore.Qt.ApplicationShortcut)
        esc.activated.connect(self.cancel_pick)
        self.bar = PlaybackBar(speed_up=1, loop=False)
        self.bar.setEnabled(False)
        self.bar.install_shortcuts(self)
        self.bar.frameChanged.connect(self._on_frame)

        central = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(central)
        v.setContentsMargins(4, 4, 4, 4)
        # 3D view above the inputs, resizable
        self.inputs_view = InputsDockView(self)
        self.run_inputs = RunInputsView()
        self.inputs_panel = InputsPanel(self.inputs_view, self.run_inputs)
        self.view_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.view_split.addWidget(self.view)
        self.view_split.addWidget(self.inputs_panel)
        self.view_split.setStretchFactor(0, 1)
        self.view_split.setCollapsible(0, False)
        self.view_split.setSizes([700, 240])
        v.addWidget(self.view_split, stretch=1)
        # run selector + playback bar
        self.playback_row = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(self.playback_row)
        h.setContentsMargins(0, 0, 0, 0)
        self.run_combo = QtWidgets.QComboBox()
        self.run_combo.setMinimumWidth(100)
        self.run_combo.setToolTip(
            "(prepare): the inputs of the next Run, initial state;\n"
            "otherwise a stored solver run to replay (details in the run list)"
        )
        self.run_combo.activated.connect(self._on_run_combo)
        h.addWidget(self.run_combo)
        h.addWidget(self.bar, stretch=1)
        # no run loaded: the combo shows "(prepare)", the playback bar is
        # disabled
        v.addWidget(self.playback_row)
        self.setCentralWidget(central)

        self._autoplay_next = False  # next load_run: play from frame 0 (after Run)

        # left: tabs Model | Actors; right: Simulation above Log. Preparing
        # the next run or replaying a stored one is chosen in the run combo /
        # run list ("(prepare)" or a run)
        self._build_menu()
        self._build_model_dock()
        self._build_actors_dock()
        self._build_sim_dock()
        self._build_log_dock()
        # right: Simulation on top, Log below it (not tabbed)
        self.splitDockWidget(self.sim_dock, self.log_dock, QtCore.Qt.Vertical)
        self.resizeDocks([self.sim_dock, self.log_dock], [650, 250], QtCore.Qt.Vertical)
        # tabbed docks (Model | Actors): tab bar on top; it already names the
        # page, so their title bars are hidden (empty widget); the right docks
        # keep their title bars ("Simulation", "Log")
        self.setTabPosition(
            QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea,
            QtWidgets.QTabWidget.North,
        )
        for dock in (self.model_dock, self.actors_dock):
            dock.setTitleBarWidget(QtWidgets.QWidget())
        # fixed tab order (Model | Actors): Qt makes the
        # dock tab bars movable, also the ones it creates later
        self._lock_dock_tabs()
        self.installEventFilter(self)

        self.do_build()
        self.show_initial_state()

    def _build_menu(self):
        """Menu bar (on macOS: the system menu bar at the top of the screen)."""
        file_menu = self.menuBar().addMenu("File")
        self.load_action = file_menu.addAction(
            "Load model script…", self.load_script_dialog
        )
        self.load_action.setShortcut(QtGui.QKeySequence.Open)
        self.load_action.setToolTip("open a script with build(...) as the model")
        act = file_menu.addAction("Save model as script…", self.export_script_dialog)
        act.setShortcut(QtGui.QKeySequence.Save)
        act.setToolTip("save build() + GUI contributions as a Python script")

    def _lock_dock_tabs(self):
        for tb in self.findChildren(QtWidgets.QTabBar):
            if tb.parent() is self:  # the dock tab bars of the main window
                tb.setMovable(False)

    def eventFilter(self, obj, ev):
        if (
            obj is self
            and ev.type() == QtCore.QEvent.ChildAdded
            and isinstance(ev.child(), QtWidgets.QTabBar)
        ):
            # Qt sets "movable" right after creating the tab bar: lock it later
            QtCore.QTimer.singleShot(0, self._lock_dock_tabs)
        return super().eventFilter(obj, ev)

    # ------------------------------------------------------------------ #
    # docks
    # ------------------------------------------------------------------ #
    def _make_params_box(self, values=None):
        """Group box with an editor per build() parameter and "Build".
        values: start values instead of the defaults of build()."""
        values = values or {}
        box = QtWidgets.QGroupBox(
            f"{self.build_fn.__name__}(...)" if self._from_script else "System()"
        )
        if self._from_script:
            box.setToolTip(inspect.getsourcefile(self.build_fn) or "")
        else:
            box.setToolTip(
                "no build script: empty system, add contributions with 'Add'"
            )
        form = QtWidgets.QFormLayout(box)
        self.param_getters = {}
        for name, p in inspect.signature(self.build_fn).parameters.items():
            if p.default is inspect.Parameter.empty:
                continue
            ed = _editor_for(values.get(name, p.default))
            if ed is None:
                form.addRow(
                    name,
                    QtWidgets.QLabel(f"<i>{type(p.default).__name__} (default)</i>"),
                )
                continue
            widget, getter = ed
            form.addRow(name, widget)
            self.param_getters[name] = getter
        self.build_btn = QtWidgets.QPushButton("Build")
        self.build_btn.clicked.connect(self.do_build)
        form.addRow(self.build_btn)
        return box

    def _build_model_dock(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        # parameters from build() signature (replaced by File > Load)
        self.params_box = self._make_params_box()
        v.addWidget(self.params_box)

        # contribution tree + GUI editing
        h = QtWidgets.QHBoxLayout()
        self.contr_label = QtWidgets.QLabel("System")
        h.addWidget(self.contr_label)
        # shown while the list displays an old-model run; keeps its space when
        # hidden, so the buttons on the right do not move
        self.readonly_label = QtWidgets.QLabel("(read-only)")
        sp = self.readonly_label.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.readonly_label.setSizePolicy(sp)
        self.readonly_label.setToolTip(
            "select a run of the current model (or press Run) to edit again"
        )
        self.readonly_label.setVisible(False)
        h.addWidget(self.readonly_label)
        h.addStretch(1)
        self.add_btn = QtWidgets.QToolButton()
        self.add_btn.setText("Add ▾")
        self.add_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(self.add_btn)
        for type_name in CONTR_SPECS:
            menu.addAction(type_name, lambda t=type_name: self.open_dialog(t))
        self.add_btn.setMenu(menu)
        h.addWidget(self.add_btn)
        v.addLayout(h)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["name", "type", "nq", "nu", "ntau"])
        self.tree.setRootIsDecorated(False)
        self.tree.setToolTip("blue = added in the GUI (double-click to edit)")
        self.tree.itemSelectionChanged.connect(self._on_contr_selected)
        self.tree.itemDoubleClicked.connect(lambda *_: self.edit_selected())
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_context_menu)
        v.addWidget(self.tree, stretch=1)

        # initial state of selected contribution
        self.init_label = QtWidgets.QLabel("State: select a contribution")
        v.addWidget(self.init_label)
        # columns: local name | global DOF | initial value (editable) |
        #          value of the rendered frame
        self.init_table = QtWidgets.QTableWidget(0, 4)
        self.init_table.setHorizontalHeaderLabels(
            ["coordinate", "DOF", "initial", "current"]
        )
        self.init_table.horizontalHeaderItem(1).setToolTip(
            "global index: qi -> contr.qDOF[i], ui -> contr.uDOF[i]"
        )
        self.init_table.horizontalHeaderItem(3).setToolTip(
            "value in the state currently shown in the 3D view (read-only)"
        )
        self.init_table.horizontalHeader().setStretchLastSection(True)
        self.init_table.verticalHeader().setVisible(False)
        v.addWidget(self.init_table, stretch=1)
        self.apply_init_btn = QtWidgets.QPushButton("Apply initial state")
        self.apply_init_btn.clicked.connect(self.apply_initial_state)
        self.apply_init_btn.setEnabled(False)
        v.addWidget(self.apply_init_btn)

        self.model_dock = QtWidgets.QDockWidget("Model", self)
        self.model_dock.setWidget(w)
        self.model_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.model_dock)
        self.resizeDocks([self.model_dock], [380], QtCore.Qt.Horizontal)

    def _build_solver_panel(self):
        """Newton options, progress, Run / Stop (top of the Simulation tab)."""
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        box = QtWidgets.QGroupBox("Newton")
        form = QtWidgets.QFormLayout(box)
        d = SolverOptions()
        self.n_steps = QtWidgets.QSpinBox()
        self.n_steps.setRange(1, 100000)
        self.n_steps.setValue(20)
        self.atol = QtWidgets.QLineEdit(f"{d.newton_atol:g}")
        self.rtol = QtWidgets.QLineEdit(f"{d.newton_rtol:g}")
        self.max_iter = QtWidgets.QSpinBox()
        self.max_iter.setRange(1, 1000)
        self.max_iter.setValue(d.newton_max_iter)
        self.cont_unconv = QtWidgets.QCheckBox()
        form.addRow("load steps", self.n_steps)
        form.addRow("atol", self.atol)
        form.addRow("rtol", self.rtol)
        form.addRow("max iter", self.max_iter)
        form.addRow("continue if unconverged", self.cont_unconv)
        v.addWidget(box)

        # progress, then Run / Stop, right below
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        v.addWidget(self.progress)
        h = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.clicked.connect(self.run_newton)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop_newton)
        self.stop_btn.setEnabled(False)
        h.addWidget(self.run_btn)
        h.addWidget(self.stop_btn)
        v.addLayout(h)
        v.addStretch(1)
        # no taller than its content: the run list below gets the height
        w.setMaximumHeight(w.sizeHint().height())
        return w

    def _build_sim_dock(self):
        """Right tab "Simulation": solver above the run list."""
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self._build_solver_panel())
        self.runs_panel = self._build_runs_panel()
        v.addWidget(self.runs_panel, stretch=1)
        self.sim_dock = QtWidgets.QDockWidget("Simulation", self)
        self.sim_dock.setWidget(w)
        self.sim_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.sim_dock)
        self.resizeDocks([self.sim_dock], [380], QtCore.Qt.Horizontal)

    def _build_log_dock(self):
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        )

        self.log_dock = QtWidgets.QDockWidget("Log", self)
        self.log_dock.setWidget(self.log_view)
        self.log_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        # right of the 3D view, below "Simulation" (in __init__)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.log_dock)

    def _build_runs_panel(self):
        """Stored runs (bottom of the Simulation tab)."""
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(2, 2, 2, 2)
        self.runs_tree = _RunsTree()
        self.runs_tree.setHeaderLabels(
            ["#", "label", "model", "states", "status"]
        )
        self.runs_tree.setRootIsDecorated(False)
        self.runs_tree.setToolTip(
            "select a run to replay it; double-click the label to rename;\n"
            "right-click: rename / delete;\n"
            "gray = computed with an older model (replay only)"
        )
        self.runs_tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.runs_tree.customContextMenuRequested.connect(self._runs_context_menu)
        self.runs_tree.itemSelectionChanged.connect(self._on_run_selected)
        self.runs_tree.itemChanged.connect(self._on_run_renamed)
        v.addWidget(self.runs_tree, stretch=1)
        self.final_to_init_btn = QtWidgets.QPushButton(
            "Use current frame as initial state"
        )
        self.final_to_init_btn.setToolTip(
            "q0 <- q of the frame shown in the 3D view, u0 <- 0,\n"
            "tau at t=0 <- tau of that run at the frame's load factor (other points unchanged);\n"
            "then the initial state is shown, ready for the next Run"
        )
        self.final_to_init_btn.clicked.connect(self.final_to_initial)
        self.final_to_init_btn.setEnabled(False)
        v.addWidget(self.final_to_init_btn)
        h = QtWidgets.QHBoxLayout()
        h.addStretch(1)
        b = QtWidgets.QPushButton("Clear")
        b.setToolTip("delete all runs")
        b.clicked.connect(self.clear_runs)
        h.addWidget(b)
        v.addLayout(h)
        return w

    def _build_actors_dock(self):
        self.actor_tree = QtWidgets.QTreeWidget()
        self.actor_tree.setHeaderLabels(["#", "contribution", "source"])
        self.actor_tree.setRootIsDecorated(False)
        self.actor_tree.setToolTip(
            "all actors of the 3D view; click: select the actor's contribution\n"
            "(and all its actors); checkbox: show / hide the actor;\n"
            "gray = static scene decoration (no contribution)"
        )
        self.actor_tree.itemSelectionChanged.connect(self._on_actor_selected)
        self.actor_tree.itemChanged.connect(self._on_actor_toggled)

        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(self.actor_tree, stretch=1)
        v.addWidget(self._build_actor_props())

        self.actors_dock = QtWidgets.QDockWidget("Actors", self)
        self.actors_dock.setWidget(w)
        self.actors_dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        # left dock area, tab next to "Model"
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, self.actors_dock)
        self.tabifyDockWidget(self.model_dock, self.actors_dock)
        self.model_dock.raise_()

    def _build_actor_props(self):
        """Panel with the common properties of the selected actor(s).

        Every change is applied at once to all selected actors (hot edit).
        Editing removes the orange selection highlight, so the real look is
        visible. Changes live on the actors: a rebuild creates new ones.
        """
        self.prop_box = QtWidgets.QGroupBox("Properties")
        self.prop_box.setToolTip(
            "changes apply at once to all selected actors;\n"
            "editing hides the orange highlight; a rebuild resets them"
        )
        form = QtWidgets.QFormLayout(self.prop_box)

        def spin(lo, hi, step, decimals):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(decimals)
            return w

        def prop_setter(name):  # e.g. "Opacity" -> a.GetProperty().SetOpacity(v)
            return lambda a, v: getattr(a.GetProperty(), "Set" + name)(v)

        self.prop_color = QtWidgets.QPushButton()
        self.prop_color.setToolTip("choose a color (live preview)")
        self.prop_color.clicked.connect(self._choose_actor_color)
        form.addRow("color", self.prop_color)

        self.prop_repr = QtWidgets.QComboBox()
        self.prop_repr.addItems(["points", "wireframe", "surface"])  # = VTK 0, 1, 2
        # (widget, label, read(actor), write(actor, value)); color is separate
        self._prop_fields = [
            (
                spin(0, 1, 0.05, 2),
                "opacity",
                lambda a: self.scene.base_opacity(a),
                prop_setter("Opacity"),
            ),
            (
                self.prop_repr,
                "representation",
                lambda a: a.GetProperty().GetRepresentation(),
                prop_setter("Representation"),
            ),
            (
                QtWidgets.QCheckBox(),
                "show edges",
                lambda a: bool(a.GetProperty().GetEdgeVisibility()),
                prop_setter("EdgeVisibility"),
            ),
            (
                spin(0.1, 50, 0.5, 1),
                "line width",
                lambda a: a.GetProperty().GetLineWidth(),
                prop_setter("LineWidth"),
            ),
            (
                spin(0.1, 50, 0.5, 1),
                "point size",
                lambda a: a.GetProperty().GetPointSize(),
                prop_setter("PointSize"),
            ),
            (
                spin(0, 1, 0.05, 2),
                "ambient",
                lambda a: a.GetProperty().GetAmbient(),
                prop_setter("Ambient"),
            ),
            (
                spin(0, 1, 0.05, 2),
                "diffuse",
                lambda a: a.GetProperty().GetDiffuse(),
                prop_setter("Diffuse"),
            ),
            (
                spin(0, 1, 0.05, 2),
                "specular",
                lambda a: a.GetProperty().GetSpecular(),
                prop_setter("Specular"),
            ),
            (
                spin(0, 200, 5, 0),
                "specular power",
                lambda a: a.GetProperty().GetSpecularPower(),
                prop_setter("SpecularPower"),
            ),
            (
                QtWidgets.QCheckBox(),
                "pickable",
                lambda a: bool(a.GetPickable()),
                lambda a, v: a.SetPickable(v),
            ),
        ]
        for widget, label, _, write in self._prop_fields:
            if isinstance(widget, QtWidgets.QCheckBox):
                sig, conv = widget.toggled, bool
            elif isinstance(widget, QtWidgets.QComboBox):
                sig, conv = widget.currentIndexChanged, int
            else:
                sig, conv = widget.valueChanged, float
            sig.connect(
                lambda x, write=write, conv=conv: self._edit_actors(
                    lambda a: write(a, conv(x))
                )
            )
            form.addRow(label, widget)
        self.prop_box.setEnabled(False)
        return self.prop_box

    def _selected_actors(self):
        return [
            it.data(0, QtCore.Qt.UserRole) for it in self.actor_tree.selectedItems()
        ]

    def _load_actor_props(self):
        """Show the properties of the first selected actor in the panel."""
        actors = self._selected_actors()
        self.prop_box.setEnabled(bool(actors))
        self.prop_box.setTitle(
            "Properties" if len(actors) <= 1 else f"Properties ({len(actors)} actors)"
        )
        if not actors:
            return
        a = actors[0]
        self._show_color(self.scene.base_color(a))
        for widget, _, read, _ in self._prop_fields:
            widget.blockSignals(True)
            if isinstance(widget, QtWidgets.QCheckBox):
                widget.setChecked(read(a))
            elif isinstance(widget, QtWidgets.QComboBox):
                widget.setCurrentIndex(int(read(a)))
            else:
                widget.setValue(read(a))
            widget.blockSignals(False)

    def _show_color(self, rgb):
        c = QtGui.QColor.fromRgbF(*rgb)
        text = "black" if c.lightnessF() > 0.5 else "white"
        self.prop_color.setText(c.name())
        self.prop_color.setStyleSheet(f"background-color: {c.name()}; color: {text};")

    def _edit_actors(self, fn, actors=None):
        """Apply fn(actor) to the selected actors and re-render."""
        actors = self._selected_actors() if actors is None else actors
        if not actors:
            return
        self.scene.highlight_actors([])  # show the real look while editing
        for a in actors:
            fn(a)
        self._update_swatches()
        self.view.render()

    def _choose_actor_color(self):
        actors = self._selected_actors()
        if not actors:
            return
        old = [self.scene.base_color(a) for a in actors]
        dlg = QtWidgets.QColorDialog(QtGui.QColor.fromRgbF(*old[0]), self)
        # the Qt dialog (not the native one) reports every change -> live preview
        dlg.setOption(QtWidgets.QColorDialog.DontUseNativeDialog)

        def preview(c):
            rgb = (c.redF(), c.greenF(), c.blueF())
            self._edit_actors(lambda a: a.GetProperty().SetColor(*rgb), actors)
            self._show_color(rgb)

        dlg.currentColorChanged.connect(preview)
        if dlg.exec() != QtWidgets.QDialog.Accepted:  # cancel: restore
            for a, rgb in zip(actors, old):
                a.GetProperty().SetColor(*rgb)
            self._update_swatches()
            self.view.render()
        self._load_actor_props()

    def _update_swatches(self):
        t = self.actor_tree
        t.blockSignals(True)
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            it.setIcon(
                1, _color_icon(self.scene.base_color(it.data(0, QtCore.Qt.UserRole)))
            )
        t.blockSignals(False)

    def log(self, msg):
        self.log_view.appendPlainText(msg.rstrip())

    def _select_run(self, run):
        """Select `run` in the run list and load it (also if already selected)."""
        for i in range(self.runs_tree.topLevelItemCount()):
            it = self.runs_tree.topLevelItem(i)
            if it.data(0, QtCore.Qt.UserRole) == run["id"]:
                if it.isSelected():
                    self.load_run(run)  # no selection change -> no signal
                else:
                    self.runs_tree.setCurrentItem(it)  # -> load_run
                return

    # ------------------------------------------------------------------ #
    # model
    # ------------------------------------------------------------------ #
    def do_build(self):
        """build() from the script, then the GUI items on top. Returns success."""
        try:
            params = {k: get() for k, get in self.param_getters.items()}
        except Exception as e:
            self.log(f"invalid parameter: {e}")
            return False
        self.log(f"build({', '.join(f'{k}={v!r}' for k, v in params.items())})")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            t0 = perf_counter()
            ret = self.build_fn(**params)
            ret = ret if isinstance(ret, dict) else {"system": ret}
            system = ret["system"]
            base_types = {c.name: type_name_of(c) for c in system.contributions}
            if self.items:
                apply_items(system, self.items)
                system.assemble()
                self.log(f"  + {len(self.items)} GUI contribution(s)")
        except Exception:
            self.log(traceback.format_exc())
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.build_result = ret
        self.system = system
        self._model_version += 1
        self._base_types = base_types
        self._build_params = params
        self.log(
            f"  done in {perf_counter() - t0:.2f} s: nq={self.system.nq}, "
            f"nu={self.system.nu}, ntau={self.system.ntau}"
        )

        self.scene.set_system(self.system)
        if "scene_setup" in self.build_result and not getattr(
            self, "_scene_setup_done", False
        ):
            self.build_result["scene_setup"](self.scene)
            self._scene_setup_done = True
        self._fill_tree()
        self._fill_tau_table()
        self._invalidate()
        # camera before the first render (else one frame with VTK's default
        # camera, unrelated to the model); kept on rebuilds
        if not getattr(self, "_camera_set", False):
            self.show_initial_state(render=False)  # actors at q0 -> bounds
            self.scene.reset_camera()
            self._camera_set = True
        self.show_initial_state()
        return True

    # ------------------------------------------------------------------ #
    # GUI contributions (hybrid mode)
    # ------------------------------------------------------------------ #
    def types(self):
        """name -> class name of all contributions of the current system."""
        if self.system is None:
            return {}
        return {c.name: type_name_of(c) for c in self.system.contributions}

    def ref_types_for(self, item):
        """Contributions an item may reference: build() ones + GUI items before it."""
        types = dict(self._base_types)
        for it in self.items:
            if it is item:
                break
            types[it.name] = it.type
        return types

    def unique_name(self, prefix):
        names = set(self.types()) | {it.name for it in self.items}
        k = 1
        while f"{prefix}{k}" in names:
            k += 1
        return f"{prefix}{k}"

    def _item_by_name(self, name):
        return next((it for it in self.items if it.name == name), None)

    def open_dialog(self, type_name, item=None):
        if getattr(self, "_dialog", None) is not None:
            self._dialog.raise_()
            return
        self._dialog = SpecDialog(self, type_name, item)
        self._dialog.destroyed.connect(lambda *_: setattr(self, "_dialog", None))
        self._dialog.show()

    def edit_selected(self):
        if self._tree_readonly():
            return
        contr = self._selected_contr()
        item = self._item_by_name(contr.name) if contr is not None else None
        if item is None:
            if contr is not None:
                self.log(f"'{contr.name}' comes from build(); edit it in the script")
            return
        self.open_dialog(item.type, item)

    def _tree_context_menu(self, pos):
        """Right click on a contribution: Edit… / Delete (GUI-added ones only)."""
        it = self.tree.itemAt(pos)
        if it is None:
            return
        self.tree.setCurrentItem(it)  # act on the clicked row
        contr = it.data(0, QtCore.Qt.UserRole)
        editable = (
            not self._tree_readonly()
            and contr is not None
            and self._item_by_name(contr.name) is not None
        )
        # no parent: the VTK widget's winId() turns its ancestors/siblings into
        # native child windows; a popup parented into that chain gets a non-top-
        # level transient parent -> Qt warns '... must be a top level window.'
        menu = QtWidgets.QMenu()
        act_edit = menu.addAction("Edit…", self.edit_selected)
        act_del = menu.addAction("Delete", self.delete_selected)
        for a in (act_edit, act_del):
            a.setEnabled(editable)
        if not editable:
            menu.addSeparator()
            hint = (
                "old model (read-only)"
                if self._tree_readonly()
                else "from build(): edit it in the script"
            )
            menu.addAction(hint).setEnabled(False)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def delete_selected(self):
        if self._tree_readonly():
            return
        contr = self._selected_contr()
        item = self._item_by_name(contr.name) if contr is not None else None
        if item is None:
            return
        users = [
            it.name for it in self.items if item.name in it.spec.references(it.params)
        ]
        if users:
            self.log(f"cannot delete '{item.name}': used by {', '.join(users)}")
            return
        old = list(self.items)
        self.items.remove(item)
        self._rebuild_or_revert(old, f"deleted '{item.name}'")

    def validate_item(self, spec, name, params, old_item):
        if not self.run_btn.isEnabled():
            raise ValueError("solver is running; stop it first")
        if not name.isidentifier():
            raise ValueError("name must be a valid identifier (letters, digits, _)")
        taken = set(self._base_types) | {
            it.name for it in self.items if it is not old_item
        }
        if name in taken:
            raise ValueError(f"name '{name}' already exists")
        for key, d in spec.params.items():
            if d.kind == "ref" and not params[key]:
                raise ValueError(f"'{d.label or key}' is empty")
            if key.startswith("xi") and not 0.0 <= params[key] <= 1.0:
                raise ValueError(f"'{d.label or key}' must be in [0, 1]")
            if d.kind == "curve2":
                x = np.array(params[key], float)[:, 0]
                if len(x) < 2 or x[0] < 0.0 or x[-1] > 1.0 or np.any(np.diff(x) <= 0):
                    raise ValueError(
                        f"'{d.label or key}': points need increasing xi in [0, 1]"
                    )
        if "direction" in params and np.linalg.norm(params["direction"]) == 0:
            raise ValueError("direction must not be zero")
        if params.get("nelement", 1) < 1 or params.get("n_points", 2) < 2:
            raise ValueError("need nelement >= 1 and n_points >= 2")

    def commit_item(self, old_item, new_item):
        old = list(self.items)
        if old_item is None:
            self.items.append(new_item)
            msg = f"added '{new_item.name}' ({new_item.type})"
        else:
            idx = self.items.index(old_item)
            self.items[idx] = new_item
            if new_item.name != old_item.name:  # follow the rename in references
                for it in self.items:
                    for k, d in it.spec.params.items():
                        if d.kind == "ref" and it.params[k] == old_item.name:
                            it.params[k] = new_item.name
            msg = f"edited '{new_item.name}'"
        self._rebuild_or_revert(old, msg)

    def _rebuild_or_revert(self, old_items, msg):
        self.log(msg + " -> rebuild")
        if not self.do_build():
            self.log("rebuild failed -> change reverted")
            self.items = old_items
            self.do_build()

    def load_script_dialog(self):
        start = (
            str(Path(inspect.getsourcefile(self.build_fn)).resolve().parent)
            if self._from_script
            else str(Path.cwd())
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load model script", start, "Python (*.py)"
        )
        if path:
            self.load_script(path)

    def load_script(self, path):
        """Use build() of the script at `path` as the model: new parameter
        editors, build. Stored runs stay (old model).

        A script saved by the studio (STUDIO_ITEMS) comes back as it was
        saved: its base build() with the saved parameter values, plus the
        GUI contributions (editable again). Any other script: its build(),
        no GUI contributions."""
        try:
            # run without its `if __name__ == "__main__":` block
            ns = runpy.run_path(str(path), run_name="cardillo_studio")
        except Exception:
            self.log(f"loading {path} failed:\n{traceback.format_exc()}")
            QtWidgets.QMessageBox.warning(
                self, "Load model script", f"loading failed:\n{path}\n(see Log)"
            )
            return False
        build = ns.get("build")
        if not callable(build):
            QtWidgets.QMessageBox.warning(
                self, "Load model script", f"{path}\ndoes not define build(...)"
            )
            return False
        new = (build, True, [])
        values = {}
        saved = ns.get("STUDIO_ITEMS")
        if saved is not None:
            try:
                items = items_from_saved(saved)
            except Exception as e:  # e.g. a type this studio does not know
                self.log(f"STUDIO_ITEMS not usable ({e!r}) -> plain build()")
            else:
                base = ns.get("build_base")
                new = (base, True, items) if base else (empty_system, False, items)
                # the saved parameter values = the defaults of the saved build()
                values = {
                    k: p.default
                    for k, p in inspect.signature(build).parameters.items()
                    if p.default is not inspect.Parameter.empty
                }
        self.cancel_pick(silent=True)
        if self.active_run is not None:
            self.bar.pause()
            self._unload_run()
        old = (self.build_fn, self._from_script, self.items)
        old_values = dict(getattr(self, "_build_params", {}))
        self.build_fn, self._from_script, self.items = new
        self._tau_dirty, self._tau_draft = False, None
        self._scene_setup_done = False  # the new script may set up the scene
        self._camera_set = False
        self.log(
            f"loaded {path}"
            + (f" ({len(self.items)} GUI contribution(s))" if self.items else "")
        )
        self._replace_params_box(values)  # editors of the new build() parameters
        if not self.do_build():
            self.log("build of the loaded script failed -> previous model kept")
            self.build_fn, self._from_script, self.items = old
            self._replace_params_box(old_values)
            self.do_build()
            return False
        self.setWindowTitle(f"Cardillo studio - {Path(path).name}")
        return True

    def _replace_params_box(self, values=None):
        box = self._make_params_box(values)
        self.params_box.parentWidget().layout().replaceWidget(self.params_box, box)
        self.params_box.deleteLater()
        self.params_box = box

    def export_script_dialog(self):
        if self._from_script:
            src = Path(inspect.getsourcefile(self.build_fn)).resolve()
            default = str(src.with_name(src.stem + "_studio.py"))
        else:
            default = str(Path.cwd() / "studio_model.py")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save model as script", default, "Python (*.py)"
        )
        if path:
            self.write_script(path)

    def write_script(self, path):
        code = export_script(
            self.build_fn if self._from_script else None,
            self._build_params,
            self.items,
            self._base_types,
            Path(__file__).resolve().parent,
        )
        Path(path).write_text(code)
        self.log(f"saved -> {path}")

    # ------------------------------------------------------------------ #
    # picking in the 3D view
    # ------------------------------------------------------------------ #
    def request_pick(self, kind, rod_name, accept, callback):
        """kind: 'xi' (point on rod `rod_name`), 'point', or 'contr'.

        accept(contr) -> bool: which contributions a 'contr' pick may choose.
        """
        self.cancel_pick(silent=True)
        if self.active_run is not None:  # picks refer to the initial state
            self.show_prepare_state()
        self._pick = dict(kind=kind, rod=rod_name, accept=accept, callback=callback)
        self.view.set_pick_cursor(True)

    def cancel_pick(self, silent=False):
        if self._pick is None:
            return
        cb = self._pick["callback"]
        self._pick = None
        self.view.set_pick_cursor(False)
        if not silent:
            cb(None)

    def set_marker(self, point):
        self.scene.set_marker(point)
        self.view.render()

    def _on_view_clicked(self, x, y):
        hit = self._picker.Pick(x, y, 0, self.scene.renderer)
        actor = self._picker.GetActor() if hit else None
        pos = np.array(self._picker.GetPickPosition()) if hit else None
        contr = self.scene.contr_of_actor(actor) if actor is not None else None

        if self._pick is None:  # normal mode: click selects contribution / actor
            if actor is not None:
                self._select_actor(actor)
            else:  # the ray hit no actor: deselect everything
                self._clear_selection()
            return

        p, value = self._pick, None
        if p["kind"] == "point" and pos is not None:
            value, marker = tuple(pos), pos
        elif p["kind"] == "xi" and pos is not None:
            rod = self.system.contributions_map.get(p["rod"])
            xi, marker = rod_xi_of_point(rod, self._current_q, pos)
            value = round(float(xi), 4)
        elif p["kind"] == "contr" and contr is not None:
            if p["accept"](contr):
                value, marker = contr.name, pos
        if value is None:
            return  # clicked on nothing suitable: keep waiting
        self._pick = None
        self.view.set_pick_cursor(False)
        self.set_marker(marker)
        p["callback"](value)

    def _invalidate(self, keep_solver=False):
        """Model or initial state changed: stop replaying.

        keep_solver=False: system was (re)built/assembled -> cached solver is stale.
        keep_solver=True : only the initial state changed (same DOF layout),
                           the solver is reused with a new x0.
        Stored runs are kept (they hold their own system) and stay replayable.
        """
        if not keep_solver:
            self.solver = None
        self._unload_run()
        self.progress.setValue(0)
        self._refresh_runs_tree()

    def _unload_run(self):
        self.active_run = None
        self.run_inputs.set_run(None)
        self.inputs_panel.setCurrentIndex(InputsPanel.EDIT)
        self._set_tau_time(None)
        self.solution = None
        self.frames = []
        self.runs_tree.blockSignals(True)
        self.runs_tree.clearSelection()
        self.runs_tree.blockSignals(False)
        self._sync_combo()
        self.bar.set_times([0.0])
        self.bar.setEnabled(False)
        self.final_to_init_btn.setEnabled(False)

    def _ensure_current_view(self):
        """Show the current system in scene + contribution list (after replaying
        an old-model run)."""
        if self.scene.system is not self.system:
            self.scene.set_system(self.system)
        if self._tree_system is not self.system:
            self._fill_tree()

    # ------------------------------------------------------------------ #
    # stored runs
    # ------------------------------------------------------------------ #
    def _store_run(self, sol):
        self._run_counter += 1
        # copy: on non-convergence Newton returns views into its own buffers,
        # which a reused solver overwrites on the next run
        sol_copy = Solution(
            sol.system,
            t=np.array(sol.t, copy=True),
            q=np.array(sol.q, copy=True),
            u=np.array(sol.u, copy=True),
            la_g=None if sol.la_g is None else np.array(sol.la_g, copy=True),
            la_c=None if sol.la_c is None else np.array(sol.la_c, copy=True),
        )
        # inputs are locked while solving, so the knots are still this run's
        curves = [c.copy() for c in self.tau_curves]
        run = dict(
            id=self._run_counter,
            label=f"run {self._run_counter}",
            system=sol.system,
            version=self._model_version,
            sol=sol_copy,
            frames=list(sol_copy),
            success=getattr(sol, "success", True),
            gui_names={it.name for it in self.items},
            tau_curves=curves,
        )
        self.runs.append(run)
        it = QtWidgets.QTreeWidgetItem(
            [
                str(run["id"]),
                run["label"],
                f"v{run['version']}",
                str(len(sol_copy.t)),
                "ok" if run["success"] else f"stopped at {sol_copy.t[-1]:.3f}",
            ]
        )
        it.setData(0, QtCore.Qt.UserRole, run["id"])  # label renamed via _RunsTree
        self.runs_tree.blockSignals(True)
        self.runs_tree.addTopLevelItem(it)
        self.runs_tree.blockSignals(False)
        for col in range(self.runs_tree.columnCount()):
            self.runs_tree.resizeColumnToContents(col)
        self._sync_combo()
        return run, it

    def _sync_combo(self):
        """Mirror self.runs / active run into the run combo box."""
        c = self.run_combo
        c.blockSignals(True)
        c.clear()
        c.addItem(self.PREPARE_ITEM, None)  # no run loaded: preparing the next run
        for r in self.runs:
            old = "" if r["system"] is self.system else "  (old model)"
            c.addItem(f"{r['label']}{old}", r["id"])
        c.setCurrentIndex(c.findData(self.active_run["id"]) if self.active_run else 0)
        c.blockSignals(False)

    def _on_run_combo(self, index):
        rid = self.run_combo.itemData(index)
        if rid is None:  # (prepare)
            self.show_prepare_state()
            return
        for i in range(self.runs_tree.topLevelItemCount()):
            it = self.runs_tree.topLevelItem(i)
            if it.data(0, QtCore.Qt.UserRole) == rid:
                self.runs_tree.setCurrentItem(it)  # -> load_run
                return

    def show_prepare_state(self):
        """Leave the replay: the inputs of the next Run (unused edits back,
        if a replayed run's inputs replaced them) and the initial state."""
        self.bar.pause()
        if self.active_run is not None:
            self._unload_run()  # -> combo shows (prepare)
        self._restore_tau_draft()
        self.show_initial_state()

    def _run_of_item(self, it):
        rid = it.data(0, QtCore.Qt.UserRole)
        return next(r for r in self.runs if r["id"] == rid)

    def _refresh_runs_tree(self):
        """Gray out runs that belong to an older model."""
        gray, normal = QtGui.QColor("#888888"), self.runs_tree.palette().text().color()
        self.runs_tree.blockSignals(True)
        for i in range(self.runs_tree.topLevelItemCount()):
            it = self.runs_tree.topLevelItem(i)
            color = normal if self._run_of_item(it)["system"] is self.system else gray
            for col in range(self.runs_tree.columnCount()):
                it.setForeground(col, QtGui.QBrush(color))
        self.runs_tree.blockSignals(False)
        self._sync_combo()

    def _on_run_selected(self):
        items = self.runs_tree.selectedItems()
        if not items:
            return
        self.load_run(self._run_of_item(items[0]))

    def load_run(self, run):
        self.cancel_pick(silent=True)
        if self.scene.system is not run["system"]:
            self.scene.set_system(run["system"])
        if self._tree_system is not run["system"]:
            self._fill_tree(run["system"], run["gui_names"])
        self.active_run = run
        self._clear_tau_status()  # the last edit message is not about this run
        if run["system"] is self.system and len(run["tau_curves"]) == len(
            self.tau_curves
        ):
            # its inputs go into the editor (copies: the run stays as it was);
            # they are the inputs of the next Run unless edited
            if self._tau_dirty and self._tau_draft is None:
                self._tau_draft = self.tau_curves  # unused edits, see __init__
            self.tau_curves = [c.copy() for c in run["tau_curves"]]
            self._refresh_tau_views()
            self.run_inputs.set_run(None)
            self.inputs_panel.setCurrentIndex(InputsPanel.EDIT)
        else:  # older model: its inputs do not fit the editor, read-only
            self.run_inputs.set_run(run)
            self.inputs_panel.setCurrentIndex(InputsPanel.OLD_RUN)
        self._sync_combo()
        self.solution = run["sol"]
        self.frames = run["frames"]
        # a freshly computed run plays from its first frame (looping only if
        # "loop" is checked); a run selected by hand shows its last frame
        autoplay, self._autoplay_next = self._autoplay_next, False
        self.bar.set_times(run["sol"].t, idx=0 if autoplay else -1)
        self.bar.setEnabled(True)
        if autoplay:
            self.bar.play()
        current = run["system"] is self.system
        self.final_to_init_btn.setEnabled(current)
        if not current:
            self.log(
                f"replaying '{run['label']}' (model v{run['version']}, not the current model)"
            )

    def _on_run_renamed(self, it, col):
        if col == 1:
            run = self._run_of_item(it)
            run["label"] = it.text(1)
            self.runs_tree.resizeColumnToContents(1)
            self._sync_combo()
            if run is self.active_run:
                self._on_frame(self.bar.idx)

    def _runs_context_menu(self, pos):
        """Right click on a run: Rename / Remove (acts on the clicked row)."""
        it = self.runs_tree.itemAt(pos)
        if it is None:
            return
        self.runs_tree.setCurrentItem(it)  # -> load_run
        # no parent: the VTK widget's winId() turns its ancestors/siblings into
        # native child windows; a popup parented into that chain gets a non-top-
        # level transient parent -> Qt warns '... must be a top level window.'
        menu = QtWidgets.QMenu()
        menu.addAction("Rename", lambda: self.runs_tree._start_rename(it, 1))
        menu.addAction("Delete", self.remove_selected_run)
        menu.exec(self.runs_tree.viewport().mapToGlobal(pos))

    def remove_selected_run(self):
        items = self.runs_tree.selectedItems()
        if not items:
            return
        self._remove_runs([self._run_of_item(items[0])])

    def clear_runs(self):
        if not self.runs:
            return
        ans = QtWidgets.QMessageBox.question(
            self,
            "Clear runs",
            f"Delete all {len(self.runs)} run(s)? This cannot be undone.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Cancel,
        )
        if ans == QtWidgets.QMessageBox.Yes:
            self._remove_runs(list(self.runs))
            self._run_counter = 0  # numbering starts again at "run 1"

    def _remove_runs(self, runs):
        if not runs:
            return
        ids = {r["id"] for r in runs}
        tree = self.runs_tree
        active_removed = self.active_run is not None and self.active_run["id"] in ids
        # row of the active run before removal (to pick a neighbour afterwards)
        row_active = next(
            (
                i
                for i in range(tree.topLevelItemCount())
                if self.active_run is not None
                and tree.topLevelItem(i).data(0, QtCore.Qt.UserRole)
                == self.active_run["id"]
            ),
            -1,
        )
        self.runs = [r for r in self.runs if r["id"] not in ids]
        tree.blockSignals(True)
        n_before = 0  # removed rows above the active one
        for i in reversed(range(tree.topLevelItemCount())):
            if tree.topLevelItem(i).data(0, QtCore.Qt.UserRole) in ids:
                tree.takeTopLevelItem(i)
                n_before += i < row_active
        tree.blockSignals(False)
        labels = ", ".join(r["label"] for r in runs)
        self.log(f"removed {len(ids)} run(s): {labels}")
        if not active_removed:
            self._sync_combo()
        elif tree.topLevelItemCount():
            # show a neighbour: the run that moved into the active row, else the last
            row = min(row_active - n_before, tree.topLevelItemCount() - 1)
            tree.clearSelection()
            tree.setCurrentItem(tree.topLevelItem(max(row, 0)))  # -> load_run
        else:
            self._unload_run()
            self._ensure_current_view()
            self.show_initial_state()

    def show_initial_state(self, render=True):
        self._ensure_current_view()
        sys = self.system
        sol_0 = Solution(sys, t=sys.t0, q=sys.q0.copy(), u=sys.u0.copy())
        self.scene.update(sol_0, label="initial state")
        self._set_current(sol_0)
        if render:
            self.view.render()

    def _tree_readonly(self):
        """The contribution list shows the system of an old-model run."""
        return self._tree_system is not self.system

    def _fill_tree(self, system=None, gui_names=None):
        """Fill the contribution list with `system` (default: current system).

        gui_names: names to mark as GUI-added (default: current GUI items).
        Another system than the current one is shown read-only. The selection
        is kept by name; nothing is rendered here.
        """
        system = self.system if system is None else system
        if gui_names is None:
            gui_names = {it.name for it in self.items}
        selected = self._selected_contr()
        selected_name = selected.name if selected is not None else None

        self.tree.blockSignals(True)
        self.tree.clear()
        reselect = None
        for contr in system.contributions:
            item = QtWidgets.QTreeWidgetItem(
                [
                    contr.name,
                    type(contr).__name__,
                    str(getattr(contr, "nq", "")),
                    str(getattr(contr, "nu", "")),
                    str(getattr(contr, "ntau", "")),
                ]
            )
            item.setData(0, QtCore.Qt.UserRole, contr)
            if contr.name in gui_names:  # added in the GUI
                for col in range(5):
                    item.setForeground(col, QtGui.QBrush(QtGui.QColor("#4aa3ff")))
            self.tree.addTopLevelItem(item)
            if contr.name == selected_name:
                reselect = item
        if reselect is not None:
            self.tree.setCurrentItem(reselect)
        self.tree.blockSignals(False)
        for i in range(5):
            self.tree.resizeColumnToContents(i)

        self._tree_system = system
        readonly = self._tree_readonly()
        self.readonly_label.setVisible(readonly)
        self.add_btn.setEnabled(not readonly)
        self._fill_actors()
        self._on_contr_selected(render=False)

    # ------------------------------------------------------------------ #
    # actor list <-> contribution list
    # ------------------------------------------------------------------ #
    def _fill_actors(self):
        """List all actors of the scene (call after scene.set_system)."""
        t = self.actor_tree
        gray = QtGui.QBrush(QtGui.QColor("#888888"))
        t.blockSignals(True)
        t.clear()
        for i, actor in enumerate(self.scene.actors()):
            contr = self.scene.contr_of_actor(actor)
            if contr is not None:
                own = self.scene.contr_actors[contr]
                k = next(j for j, a in enumerate(own) if a is actor)
                cname = contr.name if len(own) == 1 else f"{contr.name} [{k}]"
            else:
                cname = "(scene)"
            item = QtWidgets.QTreeWidgetItem([str(i), cname, _actor_source(actor)])
            item.setData(0, QtCore.Qt.UserRole, actor)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(
                0, QtCore.Qt.Checked if actor.GetVisibility() else QtCore.Qt.Unchecked
            )
            item.setIcon(1, _color_icon(self.scene.base_color(actor)))
            if contr is None:
                for col in range(3):
                    item.setForeground(col, gray)
            else:
                item.setToolTip(1, type(contr).__name__)
            t.addTopLevelItem(item)
        t.blockSignals(False)
        for col in range(3):
            t.resizeColumnToContents(col)
        self._load_actor_props()

    def _tree_item_of(self, contr):
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            if it.data(0, QtCore.Qt.UserRole) is contr:
                return it
        return None

    def _select_actor_rows(self, actors):
        """Select exactly the rows of `actors` in the actor list (no signals)."""
        t = self.actor_tree
        t.blockSignals(True)
        t.clearSelection()
        first = None
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            a = it.data(0, QtCore.Qt.UserRole)
            if any(a is b for b in actors):
                it.setSelected(True)
                first = first or it
        if first is not None:
            t.scrollToItem(first)
        t.blockSignals(False)
        self._load_actor_props()

    def _select_actor(self, actor):
        """Select `actor`: its contribution (-> all its actors), or the actor
        alone if it is a scene decoration."""
        contr = self.scene.contr_of_actor(actor)
        if contr is not None:
            it = self._tree_item_of(contr)
            if it is not None and not it.isSelected():
                self.tree.setCurrentItem(it)  # -> _on_contr_selected
                self.tree.scrollToItem(it)
            else:
                self._select_actor_rows(self.scene.contr_actors.get(contr, []))
            return
        self._actor_syncing = True
        try:
            self.tree.clearSelection()  # -> _on_contr_selected(None)
        finally:
            self._actor_syncing = False
        self._select_actor_rows([actor])
        self.scene.highlight_actors([actor])
        self.view.render()

    def _clear_selection(self):
        """Nothing selected: contribution list, actor list, highlight."""
        self.tree.clearSelection()  # -> _on_contr_selected(None) if it changed
        self._select_actor_rows([])  # a scene decoration may still be selected
        self.scene.highlight_actors([])
        self.view.render()

    def _on_actor_selected(self):
        items = self.actor_tree.selectedItems()
        if items:
            self._select_actor(items[0].data(0, QtCore.Qt.UserRole))

    def _on_actor_toggled(self, item, col):
        if col == 0:
            actor = item.data(0, QtCore.Qt.UserRole)
            actor.SetVisibility(item.checkState(0) == QtCore.Qt.Checked)
            self.view.render()

    def _selected_contr(self):
        items = self.tree.selectedItems()
        return items[0].data(0, QtCore.Qt.UserRole) if items else None

    def _on_contr_selected(self, render=True):
        contr = self._selected_contr()
        self.scene.highlight(contr)
        if not self._actor_syncing:
            self._select_actor_rows(self.scene.contr_actors.get(contr, []))
        if render:
            self.view.render()

        t = self.init_table
        t.setRowCount(0)
        nq, nu = getattr(contr, "nq", 0), getattr(contr, "nu", 0)
        if contr is None or nq + nu == 0:
            self.init_label.setText("State: (no coordinates)")
            self.apply_init_btn.setEnabled(False)
            return
        self.init_label.setText(f"State of '{contr.name}'")
        qdof = getattr(contr, "qDOF", None) if nq else None
        udof = getattr(contr, "uDOF", None) if nu else None

        def dof(arr, i):
            return str(int(arr[i])) if arr is not None and i < len(arr) else ""

        rows = (
            [(f"q{i}", dof(qdof, i), x) for i, x in enumerate(np.atleast_1d(contr.q0))]
            if nq
            else []
        )
        rows += (
            [(f"u{i}", dof(udof, i), x) for i, x in enumerate(np.atleast_1d(contr.u0))]
            if nu
            else []
        )
        t.setRowCount(len(rows))
        right = QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        for r, (name, d, x) in enumerate(rows):
            t.setItem(r, 0, _readonly_item(name))
            t.setItem(r, 1, _readonly_item(d))
            t.item(r, 1).setTextAlignment(right)
            t.setItem(r, 2, _float_item(x))
            t.setItem(r, 3, _readonly_item(""))
            t.item(r, 3).setTextAlignment(right)
        self._update_current_column()
        self.apply_init_btn.setEnabled(not self._tree_readonly())

    def _set_current(self, sol):
        """Remember the state shown in the 3D view and mirror it in the table."""
        self._current_q = sol.q
        self._current_sol = sol
        self._update_current_column()

    def _update_current_column(self):
        contr, sol, t = self._selected_contr(), self._current_sol, self.init_table
        if contr is None or sol is None or t.rowCount() == 0:
            return
        parts = []
        try:
            if getattr(contr, "nq", 0):
                parts.append(np.asarray(sol.q)[contr.qDOF])
            if getattr(contr, "nu", 0):
                parts.append(np.asarray(sol.u)[contr.uDOF])
        except IndexError:  # state belongs to another system
            parts = []
        values = np.concatenate(parts) if parts else np.zeros(0)
        if len(values) != t.rowCount():
            for r in range(t.rowCount()):
                t.item(r, 3).setText("")
            return
        for r, x in enumerate(values):
            t.item(r, 3).setText(f"{x:.6g}")

    def apply_initial_state(self):
        contr = self._selected_contr()
        if contr is None:
            return
        try:
            values = _table_column(self.init_table, 2)
        except ValueError as e:
            self.log(f"invalid value: {e}")
            return
        s = self.system
        q0, u0 = s.q0.copy(), s.u0.copy()
        nq = getattr(contr, "nq", 0)
        if nq:
            q0[contr.qDOF] = values[:nq]
        if getattr(contr, "nu", 0):
            u0[contr.uDOF] = values[nq:]
        self._set_initial_state(q0, u0)
        self.log(f"initial state of '{contr.name}' changed (solver kept)")
        self._invalidate(keep_solver=True)
        self.show_initial_state()
        self._on_contr_selected(render=False)  # show normalized values

    def _set_initial_state(self, q0, u0):
        """New initial state *without* System.assemble().

        Only values change, not the DOF layout, so the assembled index arrays
        and the jitted Newton solver stay valid. What assemble() would add
        (consistent initial multipliers/accelerations) is not needed by
        Newton: it re-solves the equilibrium at load factor 0 from x0 anyway.
        """
        s = self.system
        q0, u0 = s.step_callback(
            s.t0, np.array(q0, dtype=float), np.array(u0, dtype=float)
        )  # e.g. normalize quaternions, as assemble() does
        for c in s.contributions:
            if hasattr(c, "nq"):
                c.q0 = q0[c.my_qDOF].copy()
            if hasattr(c, "nu"):
                c.u0 = u0[c.my_uDOF].copy()
        s.q0, s.u0 = q0, u0
        if self.solver is not None:  # new start value, old multipliers as guess
            x0 = self.solver._x0_init
            self.solver._x0_init = np.concatenate((q0, x0[s.nq :]))

    def _fill_tau_table(self):
        """New system: inputs from build()'s tau(t) at t=0 and t=1, except for
        inputs of the previous model with the same contribution name and
        component, which keep their curve."""
        self._tau_draft = None  # stashed for the old DOF layout
        sys = self.system
        labels = [("", 0)] * sys.ntau
        for contr in sys.contributions:
            if hasattr(contr, "tauDOF"):
                for k, dof in enumerate(np.atleast_1d(contr.tauDOF)):
                    labels[int(dof)] = (contr.name, k)

        def tau_at(t):
            # build() may have set a tau(t) that only knows its own inputs; GUI
            # inputs are appended after them (tauDOF follows the add order)
            try:
                tau = np.atleast_1d(np.asarray(sys.tau(t), float))
            except Exception:
                tau = np.zeros(0)
            out = np.zeros(sys.ntau)
            n = min(len(tau), sys.ntau)
            out[:n] = tau[:n]
            return out

        tau0, tau1 = tau_at(0.0), tau_at(1.0)
        old = dict(zip(self._tau_labels, self.tau_curves))
        self.tau_curves = [
            (
                old[label]
                if label in old
                else np.array([[0.0, tau0[dof]], [1.0, tau1[dof]]])
            )
            for dof, label in enumerate(labels)
        ]
        self._tau_labels = labels

        rows = [c for c in sys.contributions if getattr(c, "ntau", 0)]
        self.inputs_view.set_contributions(rows)
        if self._inputs_window is not None:  # new contributions, same checks
            self._inputs_window.set_contributions(rows)

    def _tau_panels(self):
        """All editable curve panels (Inputs tab + separate window)."""
        panels = list(self.inputs_view.panels)
        if self._inputs_window is not None:
            panels += list(self._inputs_window.panels.values())
        return panels

    def _on_tau_edited(self, source):
        """A curve was edited in `source`: redraw the other views of it.

        While replaying, an edit ends the replay: back to preparing the next
        run (the edited inputs), the initial state is shown.
        """
        for panel in self._tau_panels():
            if panel is not source and panel.contr is source.contr:
                panel.refresh()
        self._tau_dirty = True
        self._tau_draft = None  # these edits replace older unused ones
        if self.active_run is not None:
            self.bar.pause()
            self.log(
                f"inputs of '{self.active_run['label']}' edited -> "
                "preparing a new run (initial state)"
            )
            self._invalidate(keep_solver=True)
            self.show_initial_state()

    def _restore_tau_draft(self):
        """Back to the unused edits that a replayed run's inputs replaced."""
        if self._tau_draft is not None:
            if len(self._tau_draft) == len(self.tau_curves):
                self.tau_curves = self._tau_draft
                self._refresh_tau_views()
            self._tau_draft = None

    def _refresh_tau_views(self):
        """self.tau_curves replaced: redraw all curve panels."""
        self.inputs_view.refresh()
        if self._inputs_window is not None:
            self._inputs_window.refresh()

    def _clear_tau_status(self):
        """Clear the 'last edit' messages (Inputs + separate window)."""
        self.inputs_view.status.clear()
        if self._inputs_window is not None:
            self._inputs_window.status.clear()

    def _set_tau_time(self, t):
        """Mark load factor t in all editable plots (None: no mark)."""
        for panel in self._tau_panels():
            panel.set_time(t)

    def open_inputs_window(self, contr=None):
        """Show the inputs window; `contr` is checked there (if there is room)."""
        w = self._inputs_window
        if w is None:
            w = self._inputs_window = InputsWindow(self)
            w.set_contributions(
                [c for c in self.system.contributions if getattr(c, "ntau", 0)]
            )
            w.set_locked(not self.run_btn.isEnabled())
        if contr is None:
            w.show()
            w.raise_()
        else:
            w.show_contr(contr)

    # ------------------------------------------------------------------ #
    # solver
    # ------------------------------------------------------------------ #
    def _set_running(self, running):
        self.run_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.model_dock.widget().setEnabled(not running)
        self.load_action.setEnabled(not running)
        self.inputs_view.set_locked(running)
        if self._inputs_window is not None:
            self._inputs_window.set_locked(running)
        self.bar.setEnabled(not running and bool(self.frames))
        self.runs_panel.setEnabled(not running)
        self.run_combo.setEnabled(not running)
        self.final_to_init_btn.setEnabled(
            not running
            and self.active_run is not None
            and self.active_run["system"] is self.system
        )

    def run_newton(self):
        sys = self.system
        if sys.nq == 0:
            self.log(
                "nothing to solve: the model has no coordinates (add a contribution)"
            )
            return
        try:
            options = replace(
                SolverOptions(),
                newton_atol=float(self.atol.text()),
                newton_rtol=float(self.rtol.text()),
                newton_max_iter=self.max_iter.value(),
                continue_with_unconverged=self.cont_unconv.isChecked(),
            )
            if sys.ntau:
                curves = [c.copy() for c in self.tau_curves]
                sys.set_tau(lambda t, curves=curves: tau_eval(curves, t))
        except Exception as e:
            self.log(f"invalid solver input: {e}")
            return

        self.bar.pause()
        self._unload_run()
        self._ensure_current_view()
        self._tau_dirty, self._tau_draft = False, None  # the inputs shown are used
        self.progress.setValue(0)
        self._worker = NewtonWorker(sys, self.solver, self.n_steps.value(), options)
        self._thread = QtCore.QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.status.connect(self.log)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_solved)
        self._worker.failed.connect(self._on_failed)
        for sig in (self._worker.finished, self._worker.failed):
            sig.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._set_running(True)
        self._thread.start()

    def stop_newton(self):
        if self._worker is not None:
            self._worker.stop()
            self.log("stop requested (takes effect after the current load step)")

    def _on_progress(self, t, q):
        self.progress.setValue(int(round(t * 1000)))
        sys = self.system
        frame = Solution(sys, t=t, q=q, u=np.zeros(sys.nu))
        self.scene.update(frame, label=f"load factor {t:.3f}")
        self._set_current(frame)
        self.view.render()

    def _on_solved(self, sol, solver):
        self.solver = solver
        ok = getattr(sol, "success", True)
        run, item = self._store_run(sol)
        self.log(
            f"  {'converged' if ok else 'NOT converged'}: "
            f"{len(sol.t)} states, final load factor {sol.t[-1]:.3f} -> '{run['label']}'"
        )
        self.progress.setValue(int(round(sol.t[-1] * 1000)))
        self._set_running(False)
        self._autoplay_next = True  # load_run: play from frame 0
        self._select_run(run)  # -> load_run

    def _on_failed(self, msg):
        self.log(msg)
        self._set_running(False)

    def _on_frame(self, idx):
        if self.frames:
            f = self.frames[idx]
            prefix = f"{self.active_run['label']} · " if self.active_run else ""
            self.scene.update(f, label=f"{prefix}load factor {f.t:.3f}")
            self._set_current(f)
            self.run_inputs.set_time(f.t)
            self._set_tau_time(f.t)
            self.view.render()

    def final_to_initial(self):
        """Use the frame currently shown (sol_i) as the new initial state."""
        s, run = self.system, self.active_run
        if run is None or run["system"] is not s or not self.frames:
            return
        sol_i = self.frames[self.bar.idx]
        self._set_initial_state(sol_i.q, np.zeros(s.nu))
        # tau at t=0 <- tau of that run at the frame's load factor; other knots kept
        if len(run["tau_curves"]) == len(self.tau_curves):
            tau_i = tau_eval(run["tau_curves"], sol_i.t)
            for c, x in zip(self.tau_curves, tau_i):
                c[0, 1] = x  # first knot (t = 0)
            self._refresh_tau_views()
            self._tau_dirty, self._tau_draft = True, None
        self.log(
            f"frame {self.bar.idx + 1}/{len(self.frames)} of '{run['label']}' "
            f"(load factor {sol_i.t:.3f}) -> initial state (solver kept)"
        )
        self._invalidate(keep_solver=True)
        self.show_initial_state()  # ready for the next Run
        self._on_contr_selected()

    def closeEvent(self, event):
        if self._worker is not None:
            self._worker.stop()
        if self._thread is not None:
            try:
                self._thread.quit()
                self._thread.wait(5000)
            except RuntimeError:  # already deleted
                pass
        self.bar.pause()
        self.view.Finalize()
        super().closeEvent(event)


def studio(build=None, **kwargs):
    app = get_app()
    win = Studio(build, **kwargs)
    win.showMaximized()  # window_size: the size when un-maximized
    # Ctrl+C in the terminal = closing the window (closeEvent: stop the
    # solver thread, release VTK). Python handles the signal only when it
    # runs; the timer lets it run every 0.2 s while Qt's event loop waits.
    signal.signal(signal.SIGINT, lambda *_: win.close())
    tick = QtCore.QTimer()
    tick.timeout.connect(lambda: None)
    tick.start(200)
    app.exec()


if __name__ == "__main__":
    if len(sys.argv) == 1:  # no script: empty System()
        studio()
        sys.exit(0)
    if len(sys.argv) != 2:
        print("usage: python studio.py [path/to/script_with_build.py]")
        sys.exit(1)
    # run the script without its `if __name__ == "__main__":` block
    ns = runpy.run_path(sys.argv[1], run_name="cardillo_studio")
    if "build" not in ns:
        print(f"{sys.argv[1]} does not define a function `build(...)`")
        sys.exit(1)
    studio(ns["build"])
