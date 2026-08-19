from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
FREECAD_MCP_SRC = REPO_ROOT / "freecad-mcp" / "src"
if str(FREECAD_MCP_SRC) not in sys.path:
    sys.path.insert(0, str(FREECAD_MCP_SRC))

from freecad_mcp.freecad_client import FreeCADConnection
from freecad_mcp.operations.core import execute_code_operation
from freecad_mcp.operations.external_nonlinear_beam import run_external_nonlinear_beam_operation


def append_log(logs: list[dict[str, Any]], stage: str, message: str, **extra: Any) -> None:
    entry: dict[str, Any] = {"stage": stage, "message": message}
    if extra:
        entry["extra"] = extra
    logs.append(entry)


def parse_number(text: str, patterns: list[str], default: float) -> float:
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return default


def parse_dim_mm(text: str, labels: list[str], default: float) -> float:
    label_group = "|".join(labels)
    match = re.search(rf"(?:{label_group})\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米|m|米)\b", text, re.IGNORECASE)
    if not match:
        return default
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit in {"mm", "毫米"}:
        return value
    if unit in {"cm", "厘米"}:
        return value * 10.0
    return value * 1000.0


def extract_python_code(prompt: str) -> str | None:
    text = prompt.strip()
    fenced = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        if candidate:
            return candidate

    python_markers = [
        "import freecad",
        "app.newdocument",
        "doc.addobject",
        "objectsfem.",
        "part::",
        "freecad as app",
    ]
    lowered = text.lower()
    if any(marker in lowered for marker in python_markers):
        return text
    return None


def detect_shape_kind(text: str) -> str:
    if any(token in text for token in ["box", "块", "长方体", "立方体", "cube"]):
        return "box"
    if any(token in text for token in ["sphere", "球"]):
        return "sphere"
    if any(token in text for token in ["cone", "圆锥"]):
        return "cone"
    if any(token in text for token in ["cylinder", "圆柱", "杆", "beam"]):
        return "cylinder"
    return "box"


def parse_generic_prompt(prompt: str, options: dict[str, Any]) -> dict[str, Any]:
    text = (prompt or "").lower()
    shape_kind = detect_shape_kind(text)
    generic = {
        "doc_name": options.get("docName") or "PromptGeneratedModel",
        "object_name": "Body",
        "shape_kind": shape_kind,
        "length_mm": 100.0,
        "width_mm": 20.0,
        "height_mm": 20.0,
        "radius_mm": 10.0,
        "radius1_mm": 10.0,
        "radius2_mm": 4.0,
        "angle_deg": 360.0,
        "x_mm": 0.0,
        "y_mm": 0.0,
        "z_mm": 0.0,
        "rotation_axis": "Z",
        "rotation_deg": 0.0,
        "make_fem": any(token in text for token in ["fem", "分析", "载荷", "固定", "应力", "位移", "求解"]),
        "nonlinear": bool(options.get("nonlinear", True)) or ("非线性" in text),
        "mesh_max_mm": 8.0 if options.get("fineMesh") else 15.0,
        "mesh_min_mm": 1.5 if options.get("fineMesh") else 3.0,
        "youngs_modulus_pa": 200e9,
        "poisson_ratio": 0.3,
        "density_kg_m3": 7850.0,
        "force_n": 100.0,
        "force_axis": "Z",
        "force_sign": -1.0,
        "fixed_axis": "X",
        "load_axis": "X",
        "moment_nm": 0.0,
    }

    generic["length_mm"] = parse_dim_mm(text, ["length", "长度"], generic["length_mm"])
    generic["width_mm"] = parse_dim_mm(text, ["width", "宽度"], generic["width_mm"])
    generic["height_mm"] = parse_dim_mm(text, ["height", "高度"], generic["height_mm"])

    long_match = re.search(r"长\s*(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米|m|米)", text, re.IGNORECASE)
    if long_match:
        generic["length_mm"] = parse_dim_mm(f"长度 {long_match.group(1)} {long_match.group(2)}", ["长度"], generic["length_mm"])
    wide_match = re.search(r"宽\s*(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米|m|米)", text, re.IGNORECASE)
    if wide_match:
        generic["width_mm"] = parse_dim_mm(f"宽度 {wide_match.group(1)} {wide_match.group(2)}", ["宽度"], generic["width_mm"])
    high_match = re.search(r"高\s*(\d+(?:\.\d+)?)\s*(mm|毫米|cm|厘米|m|米)", text, re.IGNORECASE)
    if high_match:
        generic["height_mm"] = parse_dim_mm(f"高度 {high_match.group(1)} {high_match.group(2)}", ["高度"], generic["height_mm"])

    dia_mm = re.search(r"(?:直径|diameter)\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*(mm|厘米|cm|毫米|m)?", text)
    if dia_mm:
        value = float(dia_mm.group(1))
        unit = dia_mm.group(2) or "mm"
        if unit in {"cm", "厘米"}:
            value *= 10.0
        elif unit == "m":
            value *= 1000.0
        generic["radius_mm"] = value / 2.0
        generic["radius1_mm"] = value / 2.0

    radius_mm = re.search(r"(?:radius|半径)\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*(mm|厘米|cm|毫米|m)?", text)
    if radius_mm:
        value = float(radius_mm.group(1))
        unit = radius_mm.group(2) or "mm"
        if unit in {"cm", "厘米"}:
            value *= 10.0
        elif unit == "m":
            value *= 1000.0
        generic["radius_mm"] = value
        generic["radius1_mm"] = value

    top_radius_mm = re.search(r"(?:top radius|顶部半径|小端半径)\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*(mm|厘米|cm|毫米|m)?", text)
    if top_radius_mm:
        value = float(top_radius_mm.group(1))
        unit = top_radius_mm.group(2) or "mm"
        if unit in {"cm", "厘米"}:
            value *= 10.0
        elif unit == "m":
            value *= 1000.0
        generic["radius2_mm"] = value

    force_match = re.search(r"(\d+(?:\.\d+)?)\s*n(?![a-z])", text, re.IGNORECASE)
    if force_match:
        generic["force_n"] = float(force_match.group(1))

    e_match = re.search(r"(?:e|young|弹性模量)\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*gpa", text)
    if e_match:
        generic["youngs_modulus_pa"] = float(e_match.group(1)) * 1e9

    nu_match = re.search(r"(?:nu|泊松比)\s*[:=：]?\s*(0\.\d+)", text)
    if nu_match:
        generic["poisson_ratio"] = float(nu_match.group(1))

    if any(token in text for token in ["steel", "普通钢", "钢材"]):
        generic["youngs_modulus_pa"] = 200e9
        generic["poisson_ratio"] = 0.3
        generic["density_kg_m3"] = 7850.0
    if any(token in text for token in ["aluminum", "铝"]):
        generic["youngs_modulus_pa"] = 70e9
        generic["poisson_ratio"] = 0.33
        generic["density_kg_m3"] = 2700.0

    if any(token in text for token in ["沿x", "x方向", "x-axis"]):
        generic["load_axis"] = "X"
        generic["fixed_axis"] = "X"
    elif any(token in text for token in ["沿y", "y方向", "y-axis"]):
        generic["load_axis"] = "Y"
        generic["fixed_axis"] = "Y"
    elif any(token in text for token in ["沿z", "z方向", "z-axis"]):
        generic["load_axis"] = "Z"
        generic["fixed_axis"] = "Z"

    if any(token in text for token in ["竖直", "vertical"]):
        generic["force_axis"] = "Z"
        generic["force_sign"] = -1.0
    elif any(token in text for token in ["水平y", "沿y受力"]):
        generic["force_axis"] = "Y"
        generic["force_sign"] = 1.0
    elif any(token in text for token in ["水平x", "沿x受力"]):
        generic["force_axis"] = "X"
        generic["force_sign"] = 1.0

    return generic


def parse_prompt(prompt: str, options: dict[str, Any]) -> dict[str, Any]:
    text = (prompt or "").lower()

    data = {
        "doc_name": options.get("docName") or "PromptGeneratedBeam",
        "beam_object_name": "Beam",
        "length_m": 1.0,
        "diameter_m": 0.01,
        "youngs_modulus_pa": 200e9,
        "poisson_ratio": 0.3,
        "transverse_force_n": 10.0,
        "end_moment_nm": 0.0,
        "n_node": 241 if not options.get("fineMesh") else 481,
        "shear_factor": 5.0 / 6.0,
        "write_result_geometry": True,
        "reference_line_name": "CenterlineRef",
        "deformed_line_name": "CenterlineDeformed",
        "include_screenshot": bool(options.get("includeScreenshot", True)),
        "view_name": "Isometric",
    }

    len_match = re.search(r"(\d+(?:\.\d+)?)\s*m(?:eter|eters|米|m)?", text)
    if len_match:
        data["length_m"] = float(len_match.group(1))

    dia_match = re.search(r"(?:直径|diameter)\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*(mm|毫米|m)?", text)
    if dia_match:
        value = float(dia_match.group(1))
        unit = dia_match.group(2) or ""
        if unit in {"mm", "毫米"}:
            data["diameter_m"] = value / 1000.0
        else:
            data["diameter_m"] = value if value <= 1.0 else value / 1000.0

    force_match = re.search(r"(\d+(?:\.\d+)?)\s*n\b", text)
    if force_match:
        data["transverse_force_n"] = float(force_match.group(1))

    e_match = re.search(r"(?:e|young|弹性模量)\s*[:=：]?\s*(\d+(?:\.\d+)?)\s*gpa", text)
    if e_match:
        data["youngs_modulus_pa"] = float(e_match.group(1)) * 1e9

    nu_match = re.search(r"(?:nu|泊松比)\s*[:=：]?\s*(0\.\d+)", text)
    if nu_match:
        data["poisson_ratio"] = float(nu_match.group(1))

    if "普通钢" in text or "steel" in text or "钢材" in text:
        data["youngs_modulus_pa"] = 200e9
        data["poisson_ratio"] = 0.3

    if "铝" in text or "aluminum" in text:
        data["youngs_modulus_pa"] = 70e9
        data["poisson_ratio"] = 0.33

    return data


def build_generic_replay_code(spec: dict[str, Any], prompt: str) -> str:
    shape_kind = spec["shape_kind"]
    doc_name = spec["doc_name"]
    object_name = spec["object_name"]
    e_gpa = spec["youngs_modulus_pa"] / 1e9
    axis = spec["fixed_axis"]

    if axis == "X":
        rotation_vector = "App.Vector(0, 1, 0)"
        rotation_deg = "90.0"
    elif axis == "Y":
        rotation_vector = "App.Vector(1, 0, 0)"
        rotation_deg = "-90.0"
    else:
        rotation_vector = "App.Vector(0, 0, 1)"
        rotation_deg = "0.0"

    if shape_kind == "cylinder":
        shape_code = f"""
obj = doc.addObject("Part::Cylinder", "{object_name}")
obj.Radius = {spec["radius_mm"]}
obj.Height = {spec["length_mm"]}
obj.Angle = {spec["angle_deg"]}
"""
    elif shape_kind == "sphere":
        shape_code = f"""
obj = doc.addObject("Part::Sphere", "{object_name}")
obj.Radius = {spec["radius_mm"]}
obj.Angle1 = -90
obj.Angle2 = 90
obj.Angle3 = 360
"""
    elif shape_kind == "cone":
        shape_code = f"""
obj = doc.addObject("Part::Cone", "{object_name}")
obj.Radius1 = {spec["radius1_mm"]}
obj.Radius2 = {spec["radius2_mm"]}
obj.Height = {spec["length_mm"]}
obj.Angle = {spec["angle_deg"]}
"""
    else:
        shape_code = f"""
obj = doc.addObject("Part::Box", "{object_name}")
obj.Length = {spec["length_mm"]}
obj.Width = {spec["width_mm"]}
obj.Height = {spec["height_mm"]}
"""

    if shape_kind in {"cylinder", "cone"}:
        placement_code = f"""
obj.Placement = App.Placement(
    App.Vector({spec["x_mm"]}, {spec["y_mm"]}, {spec["z_mm"]}),
    App.Rotation({rotation_vector}, {rotation_deg}),
)
"""
    else:
        placement_code = f"""
obj.Placement = App.Placement(
    App.Vector({spec["x_mm"]}, {spec["y_mm"]}, {spec["z_mm"]}),
    App.Rotation(App.Vector({1 if spec["rotation_axis"] == "X" else 0}, {1 if spec["rotation_axis"] == "Y" else 0}, {1 if spec["rotation_axis"] == "Z" else 0}), {spec["rotation_deg"]}),
)
"""

    fem_code = ""
    if spec["make_fem"]:
        fem_code = f"""
analysis = ObjectsFem.makeAnalysis(doc, "Analysis")

material = ObjectsFem.makeMaterialSolid(doc, "Material")
mat = material.Material
mat["Name"] = "PromptMaterial"
mat["Density"] = "{spec["density_kg_m3"]} kg/m^3"
mat["YoungsModulus"] = "{e_gpa} GPa"
mat["PoissonRatio"] = "{spec["poisson_ratio"]}"
material.Material = mat
analysis.addObject(material)

mesh = ObjectsFem.makeMeshGmsh(doc, "Mesh")
mesh.Shape = obj
mesh.CharacteristicLengthMax = {spec["mesh_max_mm"]}
mesh.CharacteristicLengthMin = {spec["mesh_min_mm"]}
analysis.addObject(mesh)
doc.recompute()
GmshTools(mesh).create_mesh()
doc.recompute()

solver_factory = getattr(ObjectsFem, "makeSolverCalculiXCcxTools", None) or getattr(ObjectsFem, "makeSolverCalculixCcxTools", None)
solver = solver_factory(doc, "CalculiX")
analysis.addObject(solver)
solver.AnalysisType = "static"
solver.GeometricalNonlinearity = "{"nonlinear" if spec["nonlinear"] else "linear"}"
solver.MaterialNonlinearity = "linear"
solver.AutomaticIncrementation = True
solver.IncrementsMaximum = 2000
solver.TimeInitialIncrement = "0.05 s"
solver.TimeMinimumIncrement = "1e-05 s"
solver.TimeMaximumIncrement = "0.1 s"
solver.TimePeriod = "1.0 s"

bbox = obj.Shape.BoundBox
axis = "{spec["fixed_axis"]}"
if axis == "X":
    fixed_target = bbox.XMin
    load_target = bbox.XMax
    face_value = lambda face: face.CenterOfMass.x
elif axis == "Y":
    fixed_target = bbox.YMin
    load_target = bbox.YMax
    face_value = lambda face: face.CenterOfMass.y
else:
    fixed_target = bbox.ZMin
    load_target = bbox.ZMax
    face_value = lambda face: face.CenterOfMass.z
    axis_vector = App.Vector(0, 0, 1)

tol = max(bbox.XLength, bbox.YLength, bbox.ZLength) * 1e-6 + 1e-6
face_infos = []
for i, face in enumerate(obj.Shape.Faces, start=1):
    is_planar = False
    normal = [0.0, 0.0, 0.0]
    aligned = False
    try:
        surf = getattr(face, "Surface", None)
        is_planar = bool(surf) and surf.__class__.__name__ == "Plane"
    except Exception:
        is_planar = False
    try:
        u_mid = 0.5 * (face.ParameterRange[0] + face.ParameterRange[1])
        v_mid = 0.5 * (face.ParameterRange[2] + face.ParameterRange[3])
        n = face.normalAt(u_mid, v_mid)
        n_len = n.Length if getattr(n, "Length", 0.0) else 0.0
        if n_len > 0:
            n = App.Vector(n.x / n_len, n.y / n_len, n.z / n_len)
            normal = [float(n.x), float(n.y), float(n.z)]
            aligned = abs(n.dot(axis_vector)) > 0.95
    except Exception:
        pass
    face_infos.append({{
        "name": f"Face{{i}}",
        "value": float(face_value(face)),
        "center": [float(face.CenterOfMass.x), float(face.CenterOfMass.y), float(face.CenterOfMass.z)],
        "area": float(face.Area),
        "planar": bool(is_planar),
        "aligned": bool(aligned),
        "normal": normal,
    }})

preferred_faces = [item for item in face_infos if item["planar"] and item["aligned"]]
search_faces = preferred_faces if preferred_faces else face_infos

fixed_candidates = [item for item in search_faces if abs(item["value"] - fixed_target) <= tol]
load_candidates = [item for item in search_faces if abs(item["value"] - load_target) <= tol]

if fixed_candidates:
    fixed_pick = max(fixed_candidates, key=lambda item: item["area"])
else:
    fixed_pick = min(search_faces, key=lambda item: abs(item["value"] - fixed_target))

if load_candidates:
    load_pick = max(load_candidates, key=lambda item: item["area"])
else:
    load_pick = min(search_faces, key=lambda item: abs(item["value"] - load_target))

fixed_face = fixed_pick["name"] if fixed_pick else None
loaded_face = load_pick["name"] if load_pick else None
print(json.dumps({{
    "face_selection": {{
        "axis": axis,
        "fixed_target": float(fixed_target),
        "load_target": float(load_target),
        "tol": float(tol),
        "fixed_face": fixed_face,
        "loaded_face": loaded_face,
        "preferred_faces": preferred_faces,
        "fixed_candidates": fixed_candidates,
        "load_candidates": load_candidates,
        "all_faces": face_infos,
    }}
}}, ensure_ascii=False))
if not fixed_face or not loaded_face:
    raise RuntimeError("Failed to resolve fixed/load faces.")

fixed = ObjectsFem.makeConstraintFixed(doc, "Fixed")
fixed.References = [(obj, fixed_face)]
analysis.addObject(fixed)

load_dir = doc.addObject("Part::Feature", "LoadDir")
force_axis = "{spec["force_axis"]}"
sign = {spec["force_sign"]}
load_face_obj = obj.Shape.getElement(loaded_face)
origin = load_face_obj.CenterOfMass
if force_axis == "X":
    tip = App.Vector(origin.x + sign * 100, origin.y, origin.z)
elif force_axis == "Y":
    tip = App.Vector(origin.x, origin.y + sign * 100, origin.z)
else:
    tip = App.Vector(origin.x, origin.y, origin.z + sign * 100)
load_dir.Shape = Part.makeLine(origin, tip)

load = ObjectsFem.makeConstraintForce(doc, "Load")
load.References = [(obj, loaded_face)]
load.Direction = (load_dir, ["Edge1"])
load.Reversed = False if sign > 0 else True
load.Force = "{spec["force_n"]} N"
analysis.addObject(load)
doc.recompute()

fea = ccxtools.FemToolsCcx(analysis=analysis, solver=solver)
fea.update_objects()
work_dir = tempfile.mkdtemp(prefix="web_prompt_generic_")
fea.setup_working_dir(work_dir)
fea.setup_ccx()
msg = fea.check_prerequisites()
if msg:
    raise RuntimeError(msg)
fea.purge_results()
run_result = fea.run()
if run_result is False:
    raise RuntimeError("CalculiX run returned False")
fea.load_results()
doc.recompute()

result_obj = next((item for item in analysis.Group if hasattr(item, "vonMises") and hasattr(item, "DisplacementLengths")), None)
summary = {{
    "result_object": result_obj.Name if result_obj is not None else None,
    "max_von_mises_mpa": max(result_obj.vonMises) if result_obj and result_obj.vonMises else None,
    "max_displacement_mm": max(result_obj.DisplacementLengths) if result_obj and result_obj.DisplacementLengths else None,
    "working_dir": work_dir,
}}
print(json.dumps(summary, ensure_ascii=False))

try:
    import FreeCADGui as Gui
    if getattr(obj, "ViewObject", None) is not None:
        obj.ViewObject.Visibility = False
    if result_obj is not None and getattr(result_obj, "ViewObject", None) is not None:
        rv = result_obj.ViewObject
        rv.Visibility = True
        for prop_name in ["DisplayMode", "Representation"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, "Surface")
            except Exception:
                pass
        for prop_name in ["ShowDisplacement", "showDisplacement", "Displacement", "ShowDeformation", "showDeformation"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, True)
            except Exception:
                pass
        for prop_name in ["ShowNodes", "showNodes", "NodeVisibility"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, False)
            except Exception:
                pass
        for prop_name in ["DisplacementFactor", "DeformationScaleFactor", "ScaleFactor"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, 10.0)
            except Exception:
                pass
    if Gui.ActiveDocument is not None and Gui.ActiveDocument.ActiveView is not None:
        Gui.ActiveDocument.ActiveView.viewIsometric()
        Gui.SendMsgToActiveView("ViewFit")
        Gui.updateGui()
except Exception as gui_exc:
    print(json.dumps({{"post_gui_warning": str(gui_exc)}}, ensure_ascii=False))
"""

    return f"""import json
import FreeCAD as App
import Part
import ObjectsFem
import tempfile
from femmesh.gmshtools import GmshTools
from femtools import ccxtools

# Prompt:
# {prompt or "No prompt provided."}

DOC = "{doc_name}"

try:
    if DOC in App.listDocuments():
        App.closeDocument(DOC)
except Exception:
    pass

doc = App.newDocument(DOC)
{shape_code}
{placement_code}
if getattr(obj, "ViewObject", None) is not None:
    obj.ViewObject.ShapeColor = (0.70, 0.80, 1.00)
    obj.ViewObject.Transparency = 10
doc.recompute()
{fem_code}
print("DOC:", doc.Name)
print("OBJECT:", obj.Name)
"""


def build_replay_code(params: dict[str, Any], prompt: str) -> str:
    length_mm = params["length_m"] * 1000.0
    radius_mm = params["diameter_m"] * 500.0
    e_gpa = params["youngs_modulus_pa"] / 1e9
    force_n = params["transverse_force_n"]
    nu = params["poisson_ratio"]
    doc_name = params["doc_name"]
    nonlinear = "nonlinear"

    return f"""import FreeCAD as App
import Part
import ObjectsFem
import tempfile
from femmesh.gmshtools import GmshTools
from femtools import ccxtools

# Prompt:
# {prompt or "No prompt provided."}

DOC = "{doc_name}"
BEAM = "Beam"
ANALYSIS = "Analysis"
MATERIAL = "Steel"
MESH = "Mesh"
FIXED = "Fixed"
LOAD = "Load"
LOAD_DIR = "LoadDir"

L_MM = {length_mm}
R_MM = {radius_mm}
E_GPA = {e_gpa}
NU = {nu}
F_N = {force_n}

try:
    if DOC in App.listDocuments():
        App.closeDocument(DOC)
except Exception:
    pass

doc = App.newDocument(DOC)

beam = doc.addObject("Part::Cylinder", BEAM)
beam.Radius = R_MM
beam.Height = L_MM
beam.Angle = 360.0
beam.Placement = App.Placement(
    App.Vector(0, 0, 0),
    App.Rotation(App.Vector(0, 1, 0), 90.0),
)
if getattr(beam, "ViewObject", None) is not None:
    beam.ViewObject.Transparency = 75
    beam.ViewObject.ShapeColor = (0.7, 0.8, 1.0)
doc.recompute()

analysis = ObjectsFem.makeAnalysis(doc, ANALYSIS)

material = ObjectsFem.makeMaterialSolid(doc, MATERIAL)
mat = material.Material
mat["Name"] = "PromptMaterial"
mat["Density"] = "7850 kg/m^3"
mat["YoungsModulus"] = f"{{E_GPA}} GPa"
mat["PoissonRatio"] = str(NU)
material.Material = mat
analysis.addObject(material)

mesh = ObjectsFem.makeMeshGmsh(doc, MESH)
mesh.Shape = beam
mesh.CharacteristicLengthMax = 5.0
mesh.CharacteristicLengthMin = 1.0
analysis.addObject(mesh)
doc.recompute()
GmshTools(mesh).create_mesh()
doc.recompute()

solver_factory = getattr(ObjectsFem, "makeSolverCalculiXCcxTools", None) or getattr(ObjectsFem, "makeSolverCalculixCcxTools", None)
solver = solver_factory(doc, "CalculiX")
analysis.addObject(solver)
solver.AnalysisType = "static"
solver.GeometricalNonlinearity = "{nonlinear}"
solver.MaterialNonlinearity = "linear"
solver.AutomaticIncrementation = True
solver.IncrementsMaximum = 2000
solver.TimeInitialIncrement = "0.05 s"
solver.TimeMinimumIncrement = "1e-05 s"
solver.TimeMaximumIncrement = "0.1 s"
solver.TimePeriod = "1.0 s"

fixed_face = next((f"Face{{i}}" for i, face in enumerate(beam.Shape.Faces, start=1) if abs(face.CenterOfMass.x - 0.0) < 1e-6), None)
loaded_face = next((f"Face{{i}}" for i, face in enumerate(beam.Shape.Faces, start=1) if abs(face.CenterOfMass.x - L_MM) < 1e-6), None)
if not fixed_face or not loaded_face:
    raise RuntimeError("Failed to resolve cantilever end faces.")

fixed = ObjectsFem.makeConstraintFixed(doc, FIXED)
fixed.References = [(beam, fixed_face)]
analysis.addObject(fixed)

load_dir = doc.addObject("Part::Feature", LOAD_DIR)
load_dir.Shape = Part.makeLine(App.Vector(L_MM, 0, 0), App.Vector(L_MM, 0, -100))

load = ObjectsFem.makeConstraintForce(doc, LOAD)
load.References = [(beam, loaded_face)]
load.Direction = (load_dir, ["Edge1"])
load.Reversed = True
load.Force = f"{{F_N}} N"
analysis.addObject(load)
doc.recompute()

fea = ccxtools.FemToolsCcx(analysis=analysis, solver=solver)
fea.update_objects()
work_dir = tempfile.mkdtemp(prefix="web_prompt_ccx_")
fea.setup_working_dir(work_dir)
fea.setup_ccx()
msg = fea.check_prerequisites()
if msg:
    raise RuntimeError(msg)
fea.purge_results()
run_result = fea.run()
if run_result is False:
    raise RuntimeError("CalculiX run returned False")
fea.load_results()
doc.recompute()

result_obj = next((obj for obj in analysis.Group if hasattr(obj, "vonMises") and hasattr(obj, "DisplacementLengths")), None)
if result_obj is None:
    raise RuntimeError("No result object found after solve.")

try:
    import FreeCADGui as Gui
    if getattr(beam, "ViewObject", None) is not None:
        beam.ViewObject.Visibility = False
    if getattr(result_obj, "ViewObject", None) is not None:
        rv = result_obj.ViewObject
        rv.Visibility = True
        for prop_name in ["DisplayMode", "Representation"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, "Surface")
            except Exception:
                pass
        for prop_name in ["ShowDisplacement", "showDisplacement", "Displacement", "ShowDeformation", "showDeformation"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, True)
            except Exception:
                pass
        for prop_name in ["ShowNodes", "showNodes", "NodeVisibility"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, False)
            except Exception:
                pass
        for prop_name in ["DisplacementFactor", "DeformationScaleFactor", "ScaleFactor"]:
            try:
                if hasattr(rv, prop_name):
                    setattr(rv, prop_name, 10.0)
            except Exception:
                pass
    if Gui.ActiveDocument is not None and Gui.ActiveDocument.ActiveView is not None:
        Gui.ActiveDocument.ActiveView.viewIsometric()
        Gui.SendMsgToActiveView("ViewFit")
        Gui.updateGui()
except Exception as gui_exc:
    print("GUI result display warning:", str(gui_exc))

print("Solved document:", doc.Name)
print("Result object:", result_obj.Name)
print("Working directory:", work_dir)
print("Max von Mises [MPa]:", max(result_obj.vonMises) if result_obj.vonMises else None)
print("Max displacement [mm]:", max(result_obj.DisplacementLengths) if result_obj.DisplacementLengths else None)
"""


def normalize_tool_response(response: list[Any]) -> tuple[dict[str, Any] | None, str | None]:
    payload = None
    screenshot_b64 = None
    for item in response:
        item_type = getattr(item, "type", None)
        if item_type == "text":
            text = getattr(item, "text", "")
            try:
                payload = json.loads(text)
            except Exception:
                payload = {"raw_text": text}
        elif item_type == "image":
            screenshot_b64 = getattr(item, "data", None)
    return payload, screenshot_b64


def main() -> int:
    request = json.loads(sys.stdin.read() or "{}")
    logs: list[dict[str, Any]] = []
    action = request.get("action", "generate_only")
    prompt = request.get("prompt", "")
    options = request.get("options", {})
    params = parse_prompt(prompt, options)
    generic_spec = parse_generic_prompt(prompt, options)
    raw_python_code = extract_python_code(prompt)
    generated_replay_code = raw_python_code if raw_python_code is not None else build_generic_replay_code(generic_spec, prompt)
    replay_code = request.get("code") or generated_replay_code
    lowered_prompt = (prompt or "").lower()
    use_external_beam_solver = any(token in lowered_prompt for token in [
        "external_nonlinear_beam",
        "simo",
        "timoshenko",
        "几何精确梁",
        "外部梁求解器",
    ])
    append_log(logs, "bridge", "Request received", prompt_preview=prompt[:160], options=options)
    append_log(logs, "bridge", "Action selected", action=action)
    append_log(logs, "bridge", "Mode selected", mode="generic_replay" if raw_python_code is None and not use_external_beam_solver else ("direct_replay" if raw_python_code is not None else "external_nonlinear_beam"))

    if action == "generate_only":
        append_log(logs, "bridge", "Generated replay code only", code_size=len(generated_replay_code), parameters=generic_spec)
        print(json.dumps({
            "ok": True,
            "mode": "generate_only",
            "note": "Prompt was translated into FreeCAD Python replay code only. No MCP/FreeCAD execution was performed.",
            "parameters": generic_spec,
            "replay_code": generated_replay_code,
            "logs": logs,
        }, ensure_ascii=False))
        return 0

    freecad = FreeCADConnection(
        host=request.get("host", "localhost"),
        port=int(request.get("port", 9875)),
        timeout=float(request.get("timeout", 150)),
    )
    append_log(logs, "mcp", "FreeCADConnection created", host=request.get("host", "localhost"), port=int(request.get("port", 9875)))

    try:
        append_log(logs, "freecad", "Pinging FreeCAD RPC server")
        ping_ok = freecad.ping()
    except Exception as exc:
        append_log(logs, "freecad", "RPC ping failed", error=str(exc))
        print(json.dumps({
            "ok": False,
            "error": f"Failed to connect to FreeCAD RPC server: {exc}",
            "replay_code": replay_code,
            "parameters": params,
            "logs": logs,
        }, ensure_ascii=False))
        return 1

    if not ping_ok:
        append_log(logs, "freecad", "RPC ping returned false")
        print(json.dumps({
            "ok": False,
            "error": "FreeCAD RPC server ping returned false.",
            "replay_code": replay_code,
            "parameters": params,
            "logs": logs,
        }, ensure_ascii=False))
        return 1

    try:
        if raw_python_code is not None:
            append_log(logs, "mcp", "Executing direct replay code", code_size=len(raw_python_code))
            tool_response = execute_code_operation(
                freecad,
                False,
                raw_python_code,
                True,
                "Isometric",
            )
            payload, screenshot_b64 = normalize_tool_response(tool_response)
            append_log(logs, "freecad", "Direct replay completed", has_payload=payload is not None, has_screenshot=bool(screenshot_b64))
            print(json.dumps({
                "ok": True,
                "mode": "generic_replay",
                "note": "Prompt was treated as direct FreeCAD Python replay code. Arbitrary shapes are supported through the submitted script.",
                "payload": payload,
                "screenshot_base64": screenshot_b64,
                "replay_code": raw_python_code,
                "logs": logs,
            }, ensure_ascii=False))
            return 0

        if action == "run_replay":
            append_log(logs, "mcp", "Executing replay code from request", code_size=len(replay_code))
            tool_response = execute_code_operation(
                freecad,
                False,
                replay_code,
                True,
                "Isometric",
            )
            payload, screenshot_b64 = normalize_tool_response(tool_response)
            append_log(logs, "freecad", "Replay execution completed", has_payload=payload is not None, has_screenshot=bool(screenshot_b64))
            print(json.dumps({
                "ok": True,
                "mode": "run_replay",
                "note": "Replay code was sent through MCP and executed in FreeCAD.",
                "payload": payload,
                "screenshot_base64": screenshot_b64,
                "replay_code": replay_code,
                "logs": logs,
            }, ensure_ascii=False))
            return 0

        if use_external_beam_solver:
            append_log(logs, "mcp", "Running external nonlinear beam operation", parameters=params)
            tool_response = run_external_nonlinear_beam_operation(
                freecad,
                False,
                **params,
            )
            payload, screenshot_b64 = normalize_tool_response(tool_response)
            append_log(logs, "freecad", "External beam operation completed", has_payload=payload is not None, has_screenshot=bool(screenshot_b64))
            print(json.dumps({
                "ok": True,
                "mode": "external_nonlinear_beam",
                "parameters": params,
                "note": "This path uses the round-cantilever external beam solver.",
                "payload": payload,
                "screenshot_base64": screenshot_b64,
                "replay_code": build_replay_code(params, prompt),
                "logs": logs,
            }, ensure_ascii=False))
            return 0

        append_log(logs, "bridge", "Generated generic replay code", code_size=len(replay_code), parameters=generic_spec)
        append_log(logs, "mcp", "Executing generated replay code")
        generic_response = execute_code_operation(
            freecad,
            False,
            replay_code,
            True,
            "Isometric",
        )
        generic_payload, generic_screenshot_b64 = normalize_tool_response(generic_response)
        append_log(logs, "freecad", "Generated replay completed", has_payload=generic_payload is not None, has_screenshot=bool(generic_screenshot_b64))
        print(json.dumps({
            "ok": True,
            "mode": "nl_generic_replay",
            "parameters": generic_spec,
            "note": "Prompt was translated into generic FreeCAD Python replay code and executed through freecad-mcp.",
            "payload": generic_payload,
            "screenshot_base64": generic_screenshot_b64,
            "replay_code": replay_code,
            "logs": logs,
        }, ensure_ascii=False))
        return 0
    except Exception as exc:
        append_log(logs, "bridge", "Execution failed", error=str(exc))
        print(json.dumps({
            "ok": False,
            "error": str(exc),
            "parameters": params,
            "replay_code": replay_code,
            "logs": logs,
        }, ensure_ascii=False))
        return 1
    finally:
        freecad.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
