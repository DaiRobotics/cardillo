"""Scene: everything that is *drawn*, independent of any window / event loop.

A Scene owns a vtkRenderer and the actors of all contributions that implement
the cardillo runtime-visual protocol:

    contr.to_vtk_actors()        -> list[vtkActor]   (called once)
    contr.update_vtk_actors(sol_i)                   (called every frame)

The Scene never calls Render() and never touches an interactor. Whoever drives
it (a plain vtkRenderWindow, a Qt widget, a trame server, an offscreen video
exporter, ...) attaches `scene.renderer` to its own render window and calls
`scene.update(sol_i)` followed by its own `Render()`.
"""

from types import SimpleNamespace

import numpy as np
from vtk import (
    vtkPlaneSource,
    vtkSphereSource,
    vtkActor,
    vtkPolyDataMapper,
    vtkRenderer,
)


class Scene:
    def __init__(self, system, background=(1.0, 1.0, 1.0)):
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(*background)

        self.system = None
        self._visual_contrs = []
        self.contr_actors = {}  # contr -> list of its actors
        self._highlighted = {}  # actor -> original (color, opacity)
        if system is not None:
            self.set_system(system)

        # time overlay
        # self._text_actor = vtkTextActor()
        # self._text_actor.SetPosition(10, 10)
        # prop = self._text_actor.GetTextProperty()
        # prop.SetFontSize(20)
        # prop.SetColor(34 / 255, 136 / 255, 50 / 255)
        # self.renderer.AddActor(self._text_actor)

    def set_system(self, system):
        """(Re)populate the scene with the contributions of `system`.

        Actors of a previous system are removed; static decorations
        (ground, points, ...) are kept.
        """
        self.highlight(None)
        for actors in self.contr_actors.values():
            for actor in actors:
                self.renderer.RemoveActor(actor)
        self.system = system
        self._visual_contrs = []
        self.contr_actors = {}
        for contr in system.contributions:
            if hasattr(contr, "to_vtk_actors"):
                self._visual_contrs.append(contr)
                actors = contr.to_vtk_actors()
                self.contr_actors[contr] = actors
                for actor in actors:
                    self.renderer.AddActor(actor)

        # Bring the new actors to the initial state right away. Some contributions
        # allocate their vtk points uninitialized (e.g. RodTendonExport uses
        # np.empty); rendering before the first update would then feed garbage to
        # filters like vtkTubeFilter ("Coincident points!").
        if hasattr(system, "q0"):  # skip for stand-in systems without a state
            initial = SimpleNamespace(
                t=getattr(system, "t0", 0.0), q=system.q0, u=getattr(system, "u0", None)
            )
            for contr in self._visual_contrs:
                contr.update_vtk_actors(initial)

    # ------------------------------------------------------------------ #
    # static decorations
    # ------------------------------------------------------------------ #
    def add_actor(self, actor):
        """Add an extra (static or externally updated) actor."""
        self.renderer.AddActor(actor)
        return actor

    def add_ground(self, x0, x1, y0, y1, z0=0.0, nx=10, ny=10):
        plane = vtkPlaneSource()
        plane.SetOrigin(x0, y0, z0)
        plane.SetPoint1(x1, y0, z0)
        plane.SetPoint2(x0, y1, z0)
        plane.SetXResolution(nx)
        plane.SetYResolution(ny)

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(plane.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetRepresentationToWireframe()
        actor.GetProperty().SetColor(0.6, 0.6, 0.6)
        return self.add_actor(actor)

    def add_points(self, points, radius=3e-3, color=(220, 50, 50), opacity=1.0):
        """Static spheres, e.g. set points of a reference trajectory."""
        actors = []
        for p in points:
            src = vtkSphereSource()
            src.SetCenter(*p)
            src.SetRadius(radius)
            src.SetThetaResolution(16)
            src.SetPhiResolution(16)
            mapper = vtkPolyDataMapper()
            mapper.SetInputConnection(src.GetOutputPort())
            actor = vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*[c / 255 for c in color])
            actor.GetProperty().SetOpacity(opacity)
            actors.append(self.add_actor(actor))
        return actors

    # ------------------------------------------------------------------ #
    # camera / selection
    # ------------------------------------------------------------------ #
    def reset_camera(self, azimuth=-60, elevation=25, view_up=(0, 0, 1)):
        """Oblique view with z up (instead of VTK's default top view)."""
        cam = self.renderer.GetActiveCamera()
        cam.SetPosition(0, -1, 0)
        cam.SetFocalPoint(0, 0, 0)
        cam.SetViewUp(*view_up)
        cam.Azimuth(azimuth + 90)
        cam.Elevation(elevation)
        self.renderer.ResetCamera()

    def set_marker(self, point=None, color=(220, 0, 180)):
        """Show a small sphere at `point` (e.g. a picked location); None hides it."""
        if not hasattr(self, "_marker"):
            self._marker_src = vtkSphereSource()
            self._marker_src.SetThetaResolution(20)
            self._marker_src.SetPhiResolution(20)
            mapper = vtkPolyDataMapper()
            mapper.SetInputConnection(self._marker_src.GetOutputPort())
            self._marker = vtkActor()
            self._marker.SetMapper(mapper)
            self._marker.PickableOff()
            self.renderer.AddActor(self._marker)
        if point is None:
            self._marker.VisibilityOff()
            return
        # size relative to the visible scene
        b = self.renderer.ComputeVisiblePropBounds()
        diag = np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]])
        self._marker_src.SetRadius(0.008 * diag if diag > 0 else 1e-3)
        self._marker_src.SetCenter(*point)
        self._marker.GetProperty().SetColor(*[c / 255 for c in color])
        self._marker.VisibilityOn()

    def contr_of_actor(self, actor):
        for contr, actors in self.contr_actors.items():
            if actor in actors:
                return contr
        return None

    def actors(self):
        """All actors of the renderer (contributions + static decorations) in
        render order, without the pick marker."""
        marker = getattr(self, "_marker", None)
        coll = self.renderer.GetActors()
        coll.InitTraversal()
        out = []
        for _ in range(coll.GetNumberOfItems()):
            actor = coll.GetNextActor()
            if actor is not marker:
                out.append(actor)
        return out

    def base_color(self, actor):
        """Color of `actor` without a highlight."""
        saved = self._highlighted.get(actor)
        return saved[0] if saved else actor.GetProperty().GetColor()

    def base_opacity(self, actor):
        """Opacity of `actor` without a highlight."""
        saved = self._highlighted.get(actor)
        return saved[1] if saved else actor.GetProperty().GetOpacity()

    def highlight(self, contr=None, color=(255, 140, 0)):
        """Highlight the actors of `contr` (None clears the highlight)."""
        self.highlight_actors(self.contr_actors.get(contr, []), color)

    def highlight_actors(self, actors, color=(255, 140, 0)):
        """Highlight the given actors (empty clears the highlight)."""
        for actor, (c, o) in self._highlighted.items():
            actor.GetProperty().SetColor(*c)
            actor.GetProperty().SetOpacity(o)
        self._highlighted = {}
        for actor in actors:
            prop = actor.GetProperty()
            self._highlighted[actor] = (prop.GetColor(), prop.GetOpacity())
            prop.SetColor(*[c / 255 for c in color])
            prop.SetOpacity(1.0)

    # ------------------------------------------------------------------ #
    # per-frame update
    # ------------------------------------------------------------------ #
    def update(self, sol_i, label=None):
        """Move all actors to the state `sol_i` (does NOT render)."""
        # self._text_actor.SetInput(label if label is not None else f"t = {sol_i.t:.3f} s")
        for contr in self._visual_contrs:
            contr.update_vtk_actors(sol_i)
