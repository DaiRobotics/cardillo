"""Reusable Qt building blocks + a playback GUI for a precomputed `Solution`.

Building blocks (also used by studio.py)
----------------------------------------
VTKView      : Qt widget showing a Scene (camera gizmo, trackball style)
PlaybackBar  : play/pause/step/slider/speed/loop over a time grid; emits
               `frameChanged(idx)` and owns the playback timer
PlotPanel    : stacked pyqtgraph plots with a draggable time cursor

SolutionPlayer combines the three for a single Solution.

Driving logic
-------------
* A QTimer fires at `fps`. On every tick the *wall-clock* time since "play"
  is mapped to simulation time (times `speed`), and the last frame with
  t <= t_target is shown. If rendering is slow, frames are skipped, so the
  playback stays real-time without a blocking while/sleep loop.
* Every way of changing the frame (timer, slider, buttons, plot cursor) ends
  up in `PlaybackBar.show_frame(idx)` -> `frameChanged(idx)`.

Shortcuts: Space = play/pause, Left/Right = step, Home/End = first/last frame.
"""

import sys
from time import perf_counter

import numpy as np
import psutil

# Qt must be imported before vtk.qt / pyqtgraph so both pick PySide6
from PySide6 import QtCore, QtGui, QtWidgets

import vtkmodules.qt

vtkmodules.qt.PyQtImpl = "PySide6"
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtk import (
    vtkInteractorStyleTrackballCamera,
    vtkCameraOrientationWidget,
    VTK_CURSOR_CROSSHAIR,
    VTK_CURSOR_DEFAULT,
    vtkTextActor,
    vtkRenderer,
)
import pyqtgraph as pg

pg.setConfigOptions(antialias=True, background="w", foreground="k")

SPEEDS = [0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]


class _NoWheelOnInputs(QtCore.QObject):
    """App-wide: the mouse wheel never changes a value (spin boxes, combo
    boxes, sliders) and never moves the focus to them. The event is ignored,
    so it goes on to the parent and a surrounding scroll area still scrolls.
    Scroll bars, item views, the 3D view (zoom) and plots are not affected.

    Focus: Qt gives focus to a Qt.WheelFocus widget *before* event filters
    see the wheel event, so the policy itself is lowered to StrongFocus
    (tab + click) when the widget is polished, i.e. before it is first shown.
    """

    _TYPES = (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QSlider)

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QtCore.QEvent.Wheel and isinstance(obj, self._TYPES):
            ev.ignore()
            return True
        if t == QtCore.QEvent.Polish and isinstance(obj, self._TYPES):
            if obj.focusPolicy() == QtCore.Qt.WheelFocus:
                obj.setFocusPolicy(QtCore.Qt.StrongFocus)
        return False


def get_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    if not hasattr(app, "_no_wheel_filter"):
        app._no_wheel_filter = _NoWheelOnInputs(app)
        app.installEventFilter(app._no_wheel_filter)
    return app


# ====================================================================== #
# VTK view
# ====================================================================== #
class _QVTKWidget(QVTKRenderWindowInteractor):
    """QVTKRenderWindowInteractor without the macOS paint/render feedback loop.

    On macOS (vtkCocoaRenderWindow, layer-backed NSView) every Render() makes
    the layer re-display, which Qt delivers as an expose -> paintEvent, whose
    default implementation calls Render() again. The main thread then spins
    forever inside paintEvent and the Qt event loop never runs.

    Here paintEvent only schedules a (deferred) render when the widget is new
    or its size changed. All other renders are explicit: Scene updates call
    render(), mouse interaction renders via the interactor.
    """

    _last_size = None
    _render_pending = False

    def paintEvent(self, ev):
        if self._size_key() != self._last_size and not self._render_pending:
            self._render_pending = True
            QtCore.QTimer.singleShot(0, self._deferred_render)

    def _deferred_render(self):
        self._render_pending = False
        self._last_size = self._size_key()
        self._Iren.Render()

    def _size_key(self):
        return (self.width(), self.height(), self.devicePixelRatioF())


class VTKView(_QVTKWidget):
    # left click without dragging, in VTK display coordinates (for picking)
    clicked = QtCore.Signal(int, int)

    def __init__(self, scene, parent=None):
        super().__init__(parent)
        self.scene = scene
        self.render_window = self.GetRenderWindow()
        self.render_window.AddRenderer(scene.renderer)

        self.iren = self.render_window.GetInteractor()
        self.iren.SetInteractorStyle(vtkInteractorStyleTrackballCamera())

        # click detection: press and release at (almost) the same position.
        # Dragging still rotates the camera as usual. Done in the Qt mouse
        # handlers, not with interactor observers: the trackball style grabs
        # the event focus on button down, so a LeftButtonReleaseEvent observer
        # on the interactor is never called.
        self._press_pos = None

        # camera orientation gizmo needs an interactor -> lives here, not in Scene
        self.cam_widget = vtkCameraOrientationWidget()
        self.cam_widget.SetParentRenderer(scene.renderer)
        self.cam_widget.SetInteractor(self.iren)
        # switched on at the first real size (resizeEvent): it takes its size
        # and corner from the window size (SquareResize); on before that, the
        # first frames show it huge and coarse over the whole view
        self._cam_size = None
        # until then a curtain over the scene: the first frames (before
        # the real size) would show it coarse and blurred. A renderer with no
        # props, added after the scene's, clears the whole view to its color.
        self._curtain = vtkRenderer()
        self._curtain.InteractiveOff()
        self.render_window.AddRenderer(self._curtain)
        # in the scene's background (also a later change of it): copied
        # before every render while the curtain is up
        self._curtain_obs = self.render_window.AddObserver(
            "StartEvent", lambda *_: self._sync_curtain()
        )
        self._sync_curtain()

        # memory usage overlay, bottom right, refreshed once per second
        self.mem_actor = vtkTextActor()
        tp = self.mem_actor.GetTextProperty()
        tp.SetFontSize(14)
        tp.SetColor(0.85, 0.85, 0.85)
        tp.SetJustificationToRight()
        tp.SetVerticalJustificationToBottom()
        coord = self.mem_actor.GetPositionCoordinate()
        coord.SetCoordinateSystemToNormalizedViewport()
        coord.SetValue(0.99, 0.01)
        scene.renderer.AddActor2D(self.mem_actor)
        self._mem_timer = QtCore.QTimer(self)
        self._mem_timer.timeout.connect(self._update_memory_usage)
        self._mem_timer.start(1000)
        self._update_memory_usage(render=False)

        self.Initialize()
        scene.reset_camera()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        QtCore.QTimer.singleShot(0, self._fit_cam_widget)  # after VTK's resize

    def _sync_curtain(self):
        """Curtain color(s) = the scene's background (plain or gradient)."""
        src, dst = self.scene.renderer, self._curtain
        if dst is None:
            return
        dst.SetBackground(src.GetBackground())
        dst.SetBackground2(src.GetBackground2())
        dst.SetGradientBackground(src.GetGradientBackground())

    def _fit_cam_widget(self):
        """Camera gizmo: on, and size / corner for the current window size."""
        size = tuple(self.render_window.GetSize())
        if min(size) < 50 or size == self._cam_size:
            return
        self._cam_size = size
        if not self.cam_widget.GetEnabled():
            if self._curtain is not None:
                self.render_window.RemoveObserver(self._curtain_obs)
                self.render_window.RemoveRenderer(self._curtain)
                self._curtain = None
            self.cam_widget.On()
        self.cam_widget.SquareResize()
        self.render()

    def mousePressEvent(self, ev):
        super().mousePressEvent(ev)  # sets the VTK event position (display coords)
        if ev.button() == QtCore.Qt.LeftButton:
            self._press_pos = self.iren.GetEventPosition()

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        if ev.button() != QtCore.Qt.LeftButton or self._press_pos is None:
            return
        x0, y0 = self._press_pos
        x1, y1 = self.iren.GetEventPosition()
        self._press_pos = None
        if abs(x1 - x0) <= 3 and abs(y1 - y0) <= 3:
            self.clicked.emit(x1, y1)

    def _update_memory_usage(self, render=True):
        proc = psutil.Process().memory_info().rss / 2**30
        vm = psutil.virtual_memory()
        # macOS: vm.used excludes compressed/wired pages; total - available
        # matches vm.percent (and roughly Activity Monitor's "memory used")
        used = (vm.total - vm.available) / 2**30
        self.mem_actor.SetInput(
            f"process {proc:.2f} GB | system {used:.1f}/"
            f"{vm.total / 2**30:.0f} GB ({vm.percent:.0f}%)"
        )
        if render and self.isVisible():
            self.render()

    def set_pick_cursor(self, on):
        self.render_window.SetCurrentCursor(
            VTK_CURSOR_CROSSHAIR if on else VTK_CURSOR_DEFAULT
        )

    def render(self):
        self.render_window.Render()

    def show_state(self, sol_i):
        self.scene.update(sol_i)
        self.render()


# ====================================================================== #
# playback bar
# ====================================================================== #
class PlaybackBar(QtWidgets.QWidget):
    frameChanged = QtCore.Signal(int)

    def __init__(self, t=None, speed_up=1.0, loop=True, fps=60, parent=None):
        super().__init__(parent)
        self.t = np.zeros(1) if t is None else np.asarray(t)
        self.idx = -1
        self.speed = speed_up
        self.playing = False
        self._t_wall0 = 0.0
        self._t_sim0 = 0.0

        h = QtWidgets.QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        style = self.style()
        SP = QtWidgets.QStyle.StandardPixmap

        def button(icon, tip, slot):
            b = QtWidgets.QToolButton()
            b.setIcon(style.standardIcon(icon))
            b.setToolTip(tip)
            b.clicked.connect(slot)
            h.addWidget(b)
            return b

        button(SP.SP_MediaSkipBackward, "First frame (Home)", lambda: self.jump(0))
        button(SP.SP_MediaSeekBackward, "Step back (Left)", lambda: self.step(-1))
        self.play_btn = button(SP.SP_MediaPlay, "Play/Pause (Space)", self.toggle_play)
        button(SP.SP_MediaSeekForward, "Step forward (Right)", lambda: self.step(+1))
        button(
            SP.SP_MediaSkipForward, "Last frame (End)", lambda: self.jump(self.n - 1)
        )

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.seek)
        self.slider.sliderPressed.connect(self.pause)
        h.addWidget(self.slider, stretch=1)

        self.time_label = QtWidgets.QLabel()
        self.time_label.setMinimumWidth(190)
        self.time_label.setFont(
            QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        )
        h.addWidget(self.time_label)

        h.addWidget(QtWidgets.QLabel("speed"))
        self.speed_box = QtWidgets.QComboBox()
        for s in SPEEDS:
            self.speed_box.addItem(f"{s:g}x", s)
        self._select_speed(speed_up)
        self.speed_box.currentIndexChanged.connect(
            lambda i: self.set_speed(self.speed_box.itemData(i))
        )
        h.addWidget(self.speed_box)

        self.loop_box = QtWidgets.QCheckBox("loop")
        self.loop_box.setChecked(loop)
        h.addWidget(self.loop_box)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(int(1000 / fps))
        self.timer.timeout.connect(self._on_tick)

        self.set_times(self.t)

    @property
    def n(self):
        return len(self.t)

    def set_times(self, t, speed_up=None, idx=0):
        """Load a new time grid and show frame `idx` (negative: from the end).

        Only that frame is shown (a single frameChanged), so e.g. loading a
        solution at its last frame does not render frame 0 first.
        """
        self.pause()
        self.t = np.asarray(t)
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.n - 1)
        self.slider.blockSignals(False)
        if speed_up is not None:
            self._select_speed(speed_up)
        self.idx = -1
        self.show_frame(idx if idx >= 0 else self.n + idx)

    def install_shortcuts(self, window):
        def sc(key, slot):
            s = QtGui.QShortcut(QtGui.QKeySequence(key), window)
            s.setContext(QtCore.Qt.WindowShortcut)
            s.activated.connect(slot)

        sc(QtCore.Qt.Key_Space, self.toggle_play)
        sc(QtCore.Qt.Key_Left, lambda: self.step(-1))
        sc(QtCore.Qt.Key_Right, lambda: self.step(+1))
        sc(QtCore.Qt.Key_Home, lambda: self.jump(0))
        sc(QtCore.Qt.Key_End, lambda: self.jump(self.n - 1))

    # ---- the single place where the current frame changes ----
    def show_frame(self, idx):
        idx = int(np.clip(idx, 0, self.n - 1))
        if idx == self.idx:
            return
        self.idx = idx
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.time_label.setText(f"t = {self.t[idx]:8.3f}  [{idx + 1}/{self.n}]")
        self.frameChanged.emit(idx)

    def seek_time(self, t):
        self.pause()
        self.show_frame(np.searchsorted(self.t, t, side="right") - 1)

    # ---- playback control ----
    def play(self):
        if self.n < 2:
            return
        if self.idx >= self.n - 1:
            self.show_frame(0)
        self._anchor()
        self.playing = True
        self.play_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MediaPause))
        self.timer.start()

    def pause(self):
        self.playing = False
        self.play_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MediaPlay))
        self.timer.stop()

    def toggle_play(self):
        self.pause() if self.playing else self.play()

    def seek(self, idx):
        """Go to a frame and keep playing if playing (used by the slider)."""
        self.show_frame(idx)
        if self.playing:
            self._anchor()

    def jump(self, idx):
        """Pause and go to a frame (first/last-frame buttons, Home/End)."""
        self.pause()
        self.show_frame(idx)

    def step(self, d):
        self.pause()
        self.show_frame(self.idx + d)

    def set_speed(self, speed):
        self.speed = speed
        if self.playing:
            self._anchor()

    def _select_speed(self, speed):
        self.speed = speed
        self.speed_box.blockSignals(True)
        self.speed_box.setCurrentIndex(int(np.argmin([abs(s - speed) for s in SPEEDS])))
        self.speed_box.blockSignals(False)

    def _anchor(self):
        """Remember the (wall time, sim time) pair playback is measured from."""
        self._t_wall0 = perf_counter()
        self._t_sim0 = self.t[self.idx]

    def _on_tick(self):
        t_target = self._t_sim0 + (perf_counter() - self._t_wall0) * self.speed
        if t_target >= self.t[-1]:
            self.show_frame(self.n - 1)
            if self.loop_box.isChecked():
                self.show_frame(0)
                self._anchor()
            else:
                self.pause()
            return
        self.show_frame(np.searchsorted(self.t, t_target, side="right") - 1)


# ====================================================================== #
# plot panel
# ====================================================================== #
class PlotPanel(pg.GraphicsLayoutWidget):
    """
    plots : dict[str, dict[str, array | (t, y)]]
        One panel per outer key, one curve per inner key. A curve is either
        `y` (sampled at `t`) or a tuple `(t, y)` with its own time grid.
        Curve labels ending in "_ref" are drawn dashed.
    """

    cursorDragged = QtCore.Signal(float)

    def __init__(self, t, plots, parent=None):
        super().__init__(parent)
        self.cursors = []
        first = None
        for row, (title, curves) in enumerate(plots.items()):
            p = self.addPlot(row=row, col=0, title=title)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.addLegend(offset=(5, 5))
            if first is None:
                first = p
            else:
                p.setXLink(first)
            for k, (label, data) in enumerate(curves.items()):
                tc, yc = data if isinstance(data, tuple) else (t, data)
                style = (
                    QtCore.Qt.DashLine
                    if label.endswith("_ref")
                    else QtCore.Qt.SolidLine
                )
                pen = pg.mkPen(COLORS[k % len(COLORS)], width=2, style=style)
                p.plot(np.asarray(tc), np.asarray(yc), pen=pen, name=label)

            cursor = pg.InfiniteLine(
                pos=t[0], angle=90, movable=True, pen=pg.mkPen("k")
            )
            cursor.sigDragged.connect(
                lambda line: self.cursorDragged.emit(line.value())
            )
            p.addItem(cursor)
            self.cursors.append(cursor)

    def set_time(self, t):
        for c in self.cursors:
            c.blockSignals(True)
            c.setValue(t)
            c.blockSignals(False)


# ====================================================================== #
# player window
# ====================================================================== #
class SolutionPlayer(QtWidgets.QMainWindow):
    def __init__(
        self,
        scene,
        solution,
        plots=None,
        speed_up=1.0,
        loop=True,
        fps=60,
        window_size=(1400, 800),
        title="Cardillo player",
    ):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(*window_size)

        self.scene = scene
        self.frames = list(solution)  # random access (Solution is only iterable)
        t = np.asarray(solution.t)

        self.view = VTKView(scene, self)
        self.plot_panel = PlotPanel(t, plots) if plots else None
        self.bar = PlaybackBar(t, speed_up=speed_up, loop=loop, fps=fps)
        self.bar.install_shortcuts(self)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(self.view)
        if self.plot_panel:
            splitter.addWidget(self.plot_panel)
            splitter.setSizes([int(window_size[0] * 0.6), int(window_size[0] * 0.4)])
            self.plot_panel.cursorDragged.connect(self.bar.seek_time)

        central = QtWidgets.QWidget()
        vbox = QtWidgets.QVBoxLayout(central)
        vbox.setContentsMargins(4, 4, 4, 4)
        vbox.addWidget(splitter, stretch=1)
        vbox.addWidget(self.bar)
        self.setCentralWidget(central)

        self.bar.frameChanged.connect(self._on_frame)
        self._on_frame(self.bar.idx)

    def _on_frame(self, idx):
        sol_i = self.frames[idx]
        self.view.show_state(sol_i)
        if self.plot_panel:
            self.plot_panel.set_time(sol_i.t)

    def closeEvent(self, event):
        self.bar.pause()
        self.view.Finalize()
        super().closeEvent(event)


def play(scene, solution, plots=None, **kwargs):
    """Blocking convenience call, analogous to Plotter.render_solution."""
    app = get_app()
    win = SolutionPlayer(scene, solution, plots=plots, **kwargs)
    win.show()
    app.exec()
