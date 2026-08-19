import FreeCAD as App
import Part
import Fem
import ObjectsFem
from femtools import ccxtools
import femmesh.gmshtools

# 1. Create a new document
doc = App.newDocument("Cantilever_Beam_FEA")
doc.Label = "Cantilever Beam FEA"

# 2. Create the Geometry (A simple 3D Box acting as a beam)
# Dimensions: Length 1000mm, Width 50mm, Height 100mm
beam = doc.addObject("Part::Box", "Beam")
beam.Length = 1000
beam.Width = 50
beam.Height = 100
doc.recompute()

# 3. Create the FEM Analysis Container
analysis = ObjectsFem.makeAnalysis(doc, "Analysis")

# 4. Add the Solver (CalculiX)
solver = ObjectsFem.makeSolverCalculiX(doc, "CalculiX")
solver.GeometricNonlinearity = 'linear' # Linear static analysis
analysis.addObject(solver)

# 5. Define the Material (Steel)
material = ObjectsFem.makeMaterialSolid(doc, "MaterialSteel")
mat = material.Material
mat['Name'] = 'Steel-Generic'
mat['YoungsModulus'] = '210000 MPa'
mat['PoissonRatio'] = '0.3'
mat['Density'] = '7900 kg/m^3'
material.Material = mat
analysis.addObject(material)

# 6. Generate the Mesh (using Gmsh)
mesh_obj = ObjectsFem.makeMeshGmsh(doc, "FEMMeshGmsh")
mesh_obj.Shape = beam
mesh_obj.CharacteristicLengthMax = 20.0 # Mesh element size in mm
doc.recompute()

# Run the Gmsh mesher
gmsh_mesh = femmesh.gmshtools.GmshMesh(mesh_obj)
gmsh_mesh.run_gmsh()
analysis.addObject(mesh_obj)

# 7. Apply Constraints
# Fixed Constraint on Face1 (The back face at X=0)
fixed_constraint = ObjectsFem.makeConstraintFixed(doc, "ConstraintFixed")
fixed_constraint.References = [(beam, "Face1")]
analysis.addObject(fixed_constraint)

# Force Constraint on Face2 (The front face at X=1000)
force_constraint = ObjectsFem.makeConstraintForce(doc, "ConstraintForce")
force_constraint.References = [(beam, "Face2")]
force_constraint.Force = 10000.0 # 10,000 Newtons
# Apply force in the -Z direction (downwards) using Edge5 as a reference direction
force_constraint.Direction = (beam, "Edge5") 
force_constraint.Reversed = False
analysis.addObject(force_constraint)

doc.recompute()

# 8. Run the Solver
App.Console.PrintMessage("Setting up CalculiX...\n")
fea_tool = ccxtools.FemToolsCcx(analysis, solver)
fea_tool.update_objects()
fea_tool.setup_ccx()

message = fea_tool.check_prerequisites()
if not message:
    App.Console.PrintMessage("Prerequisites met. Starting solver...\n")
    fea_tool.purge_results()
    fea_tool.run()
    fea_tool.load_results()
    App.Console.PrintMessage("FEA Analysis Complete!\n")
else:
    App.Console.PrintError("Prerequisites check failed:\n" + message + "\n")

# 9. Fit view to see the results
Gui.activeDocument().activeView().viewIsometric()
Gui.SendMsgToActiveView("ViewFit")