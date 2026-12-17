# Headless FreeCAD CAM job: one aluminium part, six operation types, two flat end mills (SURF_TOOL=ball: the 3D
# Surface pass with a third tool, a D6 ball end mill, instead of the D6 flat).
# Tested with FreeCAD 26.3 (x86_64 AppImage, extracted; opencamlib ships inside it):
#   OUT=dir SURF_SAMPLE=0.25 squashfs-root/usr/bin/freecadcmd make_part.py
# Writes all.ngc (LinuxCNC legacy post), part.json (stock box, tools, FreeCAD's own cycle-time estimates)
# and part.step. Operations reference job.Model.Group[0] (the job's clone), not the source part: 3D Surface
# fails with a TypeError otherwise. SURF_SAMPLE is the 3D Surface sample interval (FreeCAD default 1.0 mm,
# which gouges the top edge by ~0.5 mm where the chamfer meets the side walls).
import os, sys, json, math
import FreeCAD, Part
from FreeCAD import Vector as V
import Path
import Path.Main.Job as PathJob
import Path.Tool.Controller as PathToolController
from Path.Tool.toolbit import ToolBit
import Path.Op.MillFace as OpFace
import Path.Op.Adaptive as OpAdaptive
import Path.Op.Pocket as OpPocket
import Path.Op.Helix as OpHelix
import Path.Op.Profile as OpProfile
import Path.Op.Surface as OpSurface

OUT = os.environ.get("OUT", ".")
doc = FreeCAD.newDocument("part")

# Part: 80 x 60 x 20 block, top at z=20.
L, W, H = 80.0, 60.0, 20.0
blk = Part.makeBox(L, W, H)
# A: 30 x 20 rounded pocket, 8 deep (adaptive)
a = Part.makeBox(30, 20, 8, V(8, 8, H - 8))
a = a.makeFillet(4, [e for e in a.Edges if abs(e.Vertexes[0].Point.x - e.Vertexes[-1].Point.x) < 1e-6 and abs(e.Vertexes[0].Point.y - e.Vertexes[-1].Point.y) < 1e-6])
# B: 28 x 22 pocket 6 deep with a 10 mm round island (offset pocket)
b = Part.makeBox(28, 22, 6, V(44, 8, H - 6)).cut(Part.makeCylinder(5, 6, V(58, 19, H - 6)))
# C: 20 mm bore, 12 deep (helix)
c = Part.makeCylinder(10, 12, V(22, 44, H - 12))
# D: 45 deg chamfer 6 mm on the far top edge (3D surface)
body = blk.cut(a).cut(b).cut(c)
far = [e for e in body.Edges if abs(e.Vertexes[0].Point.y - W) < 1e-6 and abs(e.Vertexes[-1].Point.y - W) < 1e-6 and abs(e.Vertexes[0].Point.z - H) < 1e-6 and abs(e.Vertexes[-1].Point.z - H) < 1e-6]
body = body.makeChamfer(6, far)
part = doc.addObject("Part::Feature", "Part"); part.Shape = body
doc.recompute()

job = PathJob.Create("Job", [part], None)
# Stock: 3 mm round the sides, 1.5 mm on top (faced off), flush bottom.
st = job.Stock
for k, v in dict(ExtXneg=3, ExtXpos=3, ExtYneg=3, ExtYpos=3, ExtZneg=0, ExtZpos=1.5).items():
    if hasattr(st, k): setattr(st, k, v)
job.SetupSheet.SafeHeightOffset = 5
job.SetupSheet.ClearanceHeightOffset = 10
doc.recompute()

def tc(name, num, D, flutes, rpm, fz, ap, shape="endmill.fcstd"):
    t = ToolBit.from_shape_id(shape).attach_to_doc(doc=doc)
    t.Diameter = D
    if hasattr(t, "Flutes"): t.Flutes = flutes
    if hasattr(t, "CuttingEdgeHeight"): t.CuttingEdgeHeight = 3 * D
    if hasattr(t, "Length"): t.Length = 5 * D
    c = PathToolController.Create(name, t, num)
    c.SpindleSpeed = rpm
    c.HorizFeed = fz * flutes * rpm / 60.0  # FreeCAD stores mm/s
    c.VertFeed = 0.3 * c.HorizFeed.Value
    c.HorizRapid = 200; c.VertRapid = 100
    return c

T1 = tc("T1 D10 3fl", 1, 10.0, 3, 8000, 0.05, 10)
T2 = tc("T2 D6 3fl", 2, 6.0, 3, 10000, 0.03, 6)
BALL = os.environ.get("SURF_TOOL") == "ball"
T3 = tc("T3 D6 ball 3fl", 3, 6.0, 3, 10000, 0.03, 6, "ballend.fcstd") if BALL else None
TS = T3 if BALL else T2
job.Tools.Group = [T1, T2] + ([T3] if BALL else [])
doc.recompute()

model = job.Model.Group[0]
def faces(pred):
    return [f"Face{i+1}" for i, f in enumerate(part.Shape.Faces) if pred(f)]
def flat_at(z):
    return lambda f: f.Surface.__class__.__name__ == "Plane" and abs(f.normalAt(0.5, 0.5).z - 1) < 1e-6 and abs(f.BoundBox.ZMin - z) < 1e-6
def inbox(f, x0, x1, y0, y1):
    bb = f.BoundBox; return bb.XMin >= x0 - 1e-6 and bb.XMax <= x1 + 1e-6 and bb.YMin >= y0 - 1e-6 and bb.YMax <= y1 + 1e-6

ops = []
def add(op, tool, name):
    op.ToolController = tool; op.Label = name; ops.append(op)

f = OpFace.Create("Face", parentJob=job); add(f, T1, "FACE")
f.Base = [(model, faces(flat_at(H))[:1])]
f.BoundaryShape = "Stock"
f.StepOver = 60; f.StepDown = 2

ad = OpAdaptive.Create("Adaptive", parentJob=job); add(ad, T1, "ADAPTIVE")
ad.Base = [(model, faces(lambda f: flat_at(H - 8)(f) and inbox(f, 8, 38, 8, 28)))]
ad.StepOverPercent = 15; ad.StepDown = 8
if hasattr(ad, "FinishingProfile"): ad.FinishingProfile = True

po = OpPocket.Create("Pocket", parentJob=job); add(po, T2, "POCKET")
po.Base = [(model, faces(lambda f: flat_at(H - 6)(f) and inbox(f, 44, 72, 8, 30)))]
po.StepOver = 40; po.StepDown = 3; po.ClearingPattern = "Offset"

hx = OpHelix.Create("Helix", parentJob=job); add(hx, T2, "HELIX")
hx.Base = [(model, faces(lambda f: f.Surface.__class__.__name__ == "Cylinder" and abs(f.Surface.Radius - 10) < 1e-6))]
hx.StepOver = 40

pr = OpProfile.Create("Profile", parentJob=job); add(pr, T1, "PROFILE")
pr.Base = []  # whole model outline
pr.StepDown = 10; pr.Side = "Outside"; pr.Direction = "CW"; pr.processPerimeter = True

sf = OpSurface.Create("Surface", parentJob=job); add(sf, TS, "SURFACE")
sf.Base = [(model, faces(lambda f: f.Surface.__class__.__name__ == "Plane" and abs(f.normalAt(0.5, 0.5).z) > 0.1 and abs(f.normalAt(0.5, 0.5).z) < 0.99))]
if hasattr(sf, "StepOver"): sf.StepOver = 15
if os.environ.get("SURF_FINAL"):  # the op's FinalDepth defaults to the face bottom (z 14), which clamps a ball's tip
    sf.setExpression("FinalDepth", None); sf.FinalDepth = float(os.environ["SURF_FINAL"])
sf.CutPattern = "Line"; sf.BoundaryAdjustment = float(os.environ.get("SURF_ADJ", "6")); sf.SampleInterval = float(os.environ.get("SURF_SAMPLE", "1.0")); sf.LayerMode = "Multi-pass"; sf.StepDown = 3

doc.recompute()

# Post with the stock LinuxCNC (legacy) post, one file per operation and one for the whole job.
import importlib
post = importlib.import_module("Path.Post.scripts.linuxcnc_legacy_post")
def emit(objs, fn):
    importlib.reload(post)
    s = post.export(objs, "-", "--no-show-editor --precision 4")
    open(os.path.join(OUT, fn), "w").write(s)
    return s
report = {"ops": []}
for op in ops:
    n = len(op.Path.Commands) if op.Path else 0
    report["ops"].append({"name": op.Label, "tool": op.ToolController.Label, "commands": n, "cycleTime": str(getattr(op, "CycleTime", "")), "base": [list(b[1]) for b in op.Base] if hasattr(op, "Base") else []})
    print(op.Label, op.ToolController.Label, n, "commands", file=sys.stderr)
emit([x for t in job.Tools.Group for x in [t] + [o for o in ops if o.ToolController == t]], "all.ngc")
sb = job.Stock.Shape.BoundBox
report["stock"] = [sb.XMin, sb.YMin, sb.ZMin, sb.XMax, sb.YMax, sb.ZMax]
report["tools"] = {t.Label: {"number": int(t.ToolNumber), "shape": "ball" if t is T3 else "flat", "D": float(t.Tool.Diameter), "flutes": int(getattr(t.Tool, "Flutes", 3)), "rpm": float(t.SpindleSpeed)} for t in job.Tools.Group}
report["freecad"] = FreeCAD.Version()[:3]
part.Shape.exportStep(os.path.join(OUT, "part.step"))
json.dump(report, open(os.path.join(OUT, "part.json"), "w"), indent=1)
print(json.dumps(report), file=sys.stderr)
