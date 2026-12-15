"""Contribution specs: GUI-editable descriptions that generate cardillo code.

A spec turns a set of simple parameters (numbers, vectors, references to other
contributions by name) into a few lines of ordinary cardillo Python code.

Single source of truth: the studio *executes* exactly this code to build the
system, and "Export script" *writes* exactly this code into a .py file. So an
exported script always reproduces what was built in the GUI.

The generated code runs in a scope with
    np, system, c (dict: name -> contribution), and the cardillo classes below.

Adding a new contribution type = one more ContributionSpec subclass + @register.
"""

from dataclasses import dataclass, field
from datetime import datetime
import inspect
from pathlib import Path
import re
import textwrap

import numpy as np

from cardillo.constraints import RigidConnection
from cardillo.rods import (
    CircularCrossSection,
    CrossSectionInertias,
    DiscreteRod,
    RodTendonForce,
    Simo1986,
)
from cardillo.rods.force_line_distributed import RodGravity

IMPORT_LINES = [
    "import numpy as np",
    "",
    "from cardillo.constraints import RigidConnection",
    "from cardillo.rods import (",
    "    CircularCrossSection,",
    "    CrossSectionInertias,",
    "    DiscreteRod,",
    "    RodTendonForce,",
    "    Simo1986,",
    ")",
    "from cardillo.rods.force_line_distributed import RodGravity",
]

EXEC_GLOBALS = dict(
    np=np,
    RigidConnection=RigidConnection,
    CircularCrossSection=CircularCrossSection,
    CrossSectionInertias=CrossSectionInertias,
    DiscreteRod=DiscreteRod,
    RodTendonForce=RodTendonForce,
    Simo1986=Simo1986,
    RodGravity=RodGravity,
)


# ====================================================================== #
# parameter descriptions
# ====================================================================== #
@dataclass
class P:
    kind: str  # "int" | "float" | "vec3" | "ref" | "curve2"
    # "curve2": two piecewise linear curves y1(xi), y2(xi) on shared knots
    # ((xi, y1, y2), ...), increasing xi anywhere in [0, 1]; labels in ylabels
    default: object = None
    label: str = ""
    ref_types: tuple = None  # for "ref": allowed class names; None = any contribution
    pick: str = None  # None | "xi" | "point" | "contr"
    pick_rod: str = None  # for pick="xi": name of the ref param holding the rod
    tip: str = ""
    ylabels: tuple = None  # for "curve2": (label of y1, label of y2)

    def accepts(self, type_name):
        """May a "ref" parameter point to a contribution of class `type_name`?"""
        return self.ref_types is None or type_name in self.ref_types


def _f(x):
    return repr(float(x))


def _v(x):
    return "np.array([" + ", ".join(_f(xi) for xi in x) + "])"


def _m(rows):
    """Knots ((x, y, ...), ...) as source: np.array([[x, y, ...], ...])."""
    return (
        "np.array(["
        + ", ".join("[" + ", ".join(_f(x) for x in row) + "]" for row in rows)
        + "])"
    )


def _ident(name):
    s = re.sub(r"\W", "_", name)
    return s if not s[0].isdigit() else "_" + s


# ====================================================================== #
# specs
# ====================================================================== #
CONTR_SPECS = {}


def register(cls):
    CONTR_SPECS[cls.type_name] = cls()
    return cls


class ContributionSpec:
    type_name = ""
    prefix = "contr"
    params: dict = {}

    def code(self, name, p, types) -> str:
        raise NotImplementedError

    def references(self, p):
        return [p[k] for k, d in self.params.items() if d.kind == "ref"]


def _frame_from_direction(d):
    """A_IB0 whose first column is the (normalized) rod direction d."""
    e1 = np.asarray(d, float)
    e1 = e1 / np.linalg.norm(e1)
    helper = (
        np.array([0.0, 0.0, 1.0]) if abs(e1[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    )
    e2 = np.cross(helper, e1)
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.stack([e1, e2, e3], axis=1)


@register
class RodSpec(ContributionSpec):
    type_name = "DiscreteRod"
    prefix = "rod"
    params = {
        "nelement": P("int", 12, "elements"),
        "length": P("float", 0.192, "length [m]"),
        "r_base": P("float", 14e-3, "radius at xi=0 [m]"),
        "r_tip": P("float", 8.5e-3, "radius at xi=1 [m]"),
        "E": P("float", 2.563e5, "E [Pa]"),
        "G": P("float", 8.543e4, "G [Pa]"),
        "density": P("float", 1.41e3, "density [kg/m³]"),
        "damping_ratio": P("float", 0.0, "damping ratio"),
        "r_OC0": P(
            "vec3",
            (0.0, 0.0, 0.0),
            "start point",
            pick="point",
            tip="click a point in the 3D view, e.g. the tip of another rod",
        ),
        "direction": P("vec3", (1.0, 0.0, 0.0), "direction"),
    }

    def code(self, name, p, types):
        v = _ident(name)
        A = _frame_from_direction(p["direction"])
        A_code = (
            "np.array(["
            + ", ".join("[" + ", ".join(_f(x) for x in row) + "]" for row in A)
            + "])"
        )
        return textwrap.dedent(f"""\
            # ---- {name}: DiscreteRod ----
            {v}_cs = CircularCrossSection(lambda xi: {_f(p['r_base'])} * (1 - xi) + {_f(p['r_tip'])} * xi)
            {v}_E, {v}_G = {_f(p['E'])}, {_f(p['G'])}
            {v}_material = Simo1986(
                lambda xi: np.array([{v}_E, {v}_G, {v}_G]) * {v}_cs.area(xi),
                lambda xi: np.array([{v}_G, {v}_E, {v}_E]) * np.diag({v}_cs.second_moment(xi)),
            )
            {v}_q0 = DiscreteRod.pose_configuration(
                {int(p['nelement'])},
                lambda xi: np.array([xi * {_f(p['length'])}, 0.0, 0.0]),
                lambda xi: np.eye(3),
                r_OC0={_v(p['r_OC0'])},
                A_IB0={A_code},
            )
            {v} = DiscreteRod(
                {v}_cs,
                {v}_material,
                {int(p['nelement'])},
                Q={v}_q0.copy(),
                q0={v}_q0,
                cross_section_inertias=CrossSectionInertias({_f(p['density'])}, {v}_cs),
                damping_ratio={_f(p['damping_ratio'])},
                name="{name}",
            )
            system.add({v})
            c["{name}"] = {v}
            """)


# contributions with a position and an orientation (r_OP and A_IB): what a
# RigidConnection can connect (class names; CosseratRod: make_CosseratRod...)
BODY_TYPES = ("Frame", "RigidBody", "DiscreteRod", "CosseratRod")


def type_name_of(obj):
    """Class name of a contribution as the specs know it: the first known
    class in its MRO (e.g. the origin, class _Axis from Axis(Frame) -> "Frame"),
    else its own class name."""
    known = set(BODY_TYPES) | set(CONTR_SPECS)
    for cls in type(obj).__mro__:
        if cls.__name__ in known:
            return cls.__name__
    return type(obj).__name__


@register
class RigidConnectionSpec(ContributionSpec):
    type_name = "RigidConnection"
    prefix = "connection"
    params = {
        "body1": P("ref", None, "body 1", ref_types=BODY_TYPES, pick="contr"),
        "xi1": P(
            "float",
            0.0,
            "xi on body 1",
            pick="xi",
            pick_rod="body1",
            tip="only used if body 1 is a rod",
        ),
        "body2": P(
            "ref", "cardillo_origin", "body 2", ref_types=BODY_TYPES, pick="contr"
        ),
        "xi2": P(
            "float",
            0.0,
            "xi on body 2",
            pick="xi",
            pick_rod="body2",
            tip="only used if body 2 is a rod",
        ),
    }

    def code(self, name, p, types):
        v = _ident(name)
        # xi is always passed: bodies without xi (Frame, RigidBody) ignore it
        args = [
            f'c["{p["body1"]}"]',
            f'c["{p["body2"]}"]',
            f"xi1={_f(p['xi1'])}",
            f"xi2={_f(p['xi2'])}",
            f'name="{name}"',
        ]
        return textwrap.dedent(f"""\
            # ---- {name}: RigidConnection {p['body1']} <-> {p['body2']} ----
            {v} = RigidConnection({", ".join(args)})
            system.add({v})
            c["{name}"] = {v}
            """)


@register
class TendonSpec(ContributionSpec):
    type_name = "RodTendonForce"
    prefix = "tendon"
    params = {
        "rod": P("ref", None, "rod", ref_types=("DiscreteRod",), pick="contr"),
        "routing": P(
            "curve2",
            ((0.0, 0.008, 0.0), (1.0, 0.008, 0.0)),
            "routing",
            ylabels=("distance from axis [m]", "angle around axis [°]"),
            tip="tendon vertices: each point = one vertex at its xi, with its"
            " distance from the rod axis and angle;"
            " 0° = -d3 side of the cross-section, positive about d1",
        ),
    }

    def code(self, name, p, types):
        v = _ident(name)
        # Each routing point is one tendon vertex: its xi on the rod and its
        # (distance, angle) in the cross-section, passed as they are.
        # (Vertices off the rod nodes are allowed; cardillo then only warns.)
        return textwrap.dedent(f"""\
            # ---- {name}: RodTendonForce on {p['rod']} ----
            {v}_rod = c["{p['rod']}"]
            {v}_routing = {_m(p['routing'])}  # (xi, distance from axis [m], angle [deg])
            {v}_xis = {v}_routing[:, 0]
            {v}_rs = {v}_routing[:, 1]
            {v}_phis = np.deg2rad({v}_routing[:, 2])
            {v}_B_r_CPs = np.stack(
                [np.zeros_like({v}_rs), {v}_rs * np.sin({v}_phis), -{v}_rs * np.cos({v}_phis)],
                axis=1,
            )
            {v} = RodTendonForce({v}_rod, xis=list({v}_xis), B_r_CPs={v}_B_r_CPs, name="{name}")
            system.add({v})
            c["{name}"] = {v}
            """)


@register
class GravitySpec(ContributionSpec):
    type_name = "RodGravity"
    prefix = "gravity"
    params = {
        "rod": P("ref", None, "rod", ref_types=("DiscreteRod",), pick="contr"),
        "density": P("float", 1.41e3, "density [kg/m³]"),
        "g_accel": P("float", 9.81, "g [m/s²]"),
        "g_direction": P("vec3", (0.0, 0.0, -1.0), "direction"),
    }

    def code(self, name, p, types):
        v = _ident(name)
        return textwrap.dedent(f"""\
            # ---- {name}: RodGravity on {p['rod']} (τ = load factor) ----
            {v} = RodGravity(
                c["{p['rod']}"],
                {_f(p['density'])},
                g_accel={_f(p['g_accel'])},
                g_direction={_v(p['g_direction'])},
            )
            {v}.name = "{name}"
            system.add({v})
            c["{name}"] = {v}
            """)


# ====================================================================== #
# model = ordered list of {"type", "name", "params"}
# ====================================================================== #
@dataclass
class Item:
    type: str
    name: str
    params: dict = field(default_factory=dict)

    @property
    def spec(self):
        return CONTR_SPECS[self.type]

    def code(self, types):
        return self.spec.code(self.name, self.params, types)


def default_params(type_name):
    return {k: d.default for k, d in CONTR_SPECS[type_name].params.items()}


def apply_items(system, items):
    """Execute the code of all GUI items on top of an (assembled) system.

    Returns the dict name -> contribution. Raises with the failing item named.
    The caller re-assembles the system.
    """
    c = {contr.name: contr for contr in system.contributions}
    types = {n: type_name_of(o) for n, o in c.items()}
    scope = dict(EXEC_GLOBALS, system=system, c=c)
    for item in items:
        try:
            exec(item.code(types), scope)
        except Exception as e:
            raise RuntimeError(
                f"creating '{item.name}' ({item.type}) failed: {e}"
            ) from e
        types[item.name] = item.type
    return c


def _plain(v):
    """Parameter value as plain Python literals (no numpy scalars / arrays)."""
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return tuple(_plain(x) for x in v)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def _items_block(items):
    """STUDIO_ITEMS = [...]: the GUI contributions as data. File > Load reads
    them back (editable again in the GUI); build() below runs their code."""
    data = [
        {"type": it.type, "name": it.name, "params": _plain(it.params)}
        for it in items
    ]
    return (
        "# GUI contributions, read back by the studio (File > Load model\n"
        "# script…) to edit them again; build() contains their generated code\n"
        "STUDIO_ITEMS = ["
        + "".join(f"\n    {d!r}," for d in data)
        + ("\n]" if data else "]")
    )


def items_from_saved(saved):
    """Items from a STUDIO_ITEMS list; params completed with the defaults of
    the current specs. Raises KeyError for an unknown contribution type."""
    items = []
    for d in saved:
        spec = CONTR_SPECS[d["type"]]
        params = {k: dd.default for k, dd in spec.params.items()}
        params.update({k: v for k, v in d["params"].items() if k in params})
        items.append(Item(d["type"], d["name"], params))
    return items


def export_script(build_fn, build_params, items, base_types, studio_dir):
    """Python source of a hand-written-style build() = base build + GUI items.

    build_fn=None: no base script, the model starts from an empty System().
    """
    if build_fn is None:
        return _export_script_standalone(items, base_types, studio_dir)
    src = Path(inspect.getsourcefile(build_fn)).resolve()
    sig = ",\n".join(f"    {k}={v!r}" for k, v in build_params.items())
    call = ", ".join(f"{k}={k}" for k in build_params)
    types = dict(base_types)
    body = []
    for item in items:
        body.append(item.code(types))
        types[item.name] = item.type
    body = textwrap.indent("\n".join(body), "    ")
    imports = "\n".join(IMPORT_LINES)
    return f'''"""Generated by cardillo studio on {datetime.now():%Y-%m-%d %H:%M}.

Base model : {src.name} :: {build_fn.__name__}(...)
Added in the GUI: {", ".join(f"{i.name} ({i.type})" for i in items) or "-"}

Run it directly, or open it in the studio (File > Load model script…).
"""

import sys

sys.path.insert(0, r"{src.parent}")
from {src.stem} import {build_fn.__name__} as build_base

{imports}

{_items_block(items)}


def build(
{sig}
):
    ret = build_base({call})
    ret = dict(ret) if isinstance(ret, dict) else {{"system": ret}}
    system = ret["system"]
    c = {{contr.name: contr for contr in system.contributions}}

{body}
    system.assemble()
    ret.update(c)
    return ret


if __name__ == "__main__":
    sys.path.insert(0, r"{studio_dir}")
    from studio import studio

    studio(build)
'''


def _export_script_standalone(items, base_types, studio_dir):
    types = dict(base_types)
    body = []
    for item in items:
        body.append(item.code(types))
        types[item.name] = item.type
    body = textwrap.indent("\n".join(body), "    ") or "    pass"
    imports = "\n".join(["from cardillo import System"] + IMPORT_LINES)
    return f'''"""Generated by cardillo studio on {datetime.now():%Y-%m-%d %H:%M}.

Base model : empty System()
Added in the GUI: {", ".join(f"{i.name} ({i.type})" for i in items) or "-"}

Run it directly, or open it in the studio (File > Load model script…).
"""

import sys

{imports}

{_items_block(items)}


def build():
    system = System()
    c = {{contr.name: contr for contr in system.contributions}}

{body}
    system.assemble()
    ret = {{"system": system}}
    ret.update(c)
    return ret


if __name__ == "__main__":
    sys.path.insert(0, r"{studio_dir}")
    from studio import studio

    studio(build)
'''
