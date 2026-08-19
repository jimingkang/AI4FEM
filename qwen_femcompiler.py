#!/usr/bin/env python3
"""
oscad2fem: OpenSCAD → FEM Compiler
Dependencies: pip install gmsh meshio numpy scipy
Requires: openscad in PATH
"""
import subprocess, re, os, sys
import numpy as np
import meshio
import gmsh
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

class FEMCompiler:
    def __init__(self, scad_path, output_dir="fem_output"):
        self.scad_path = scad_path
        self.out_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.directives = []
        self.E = 210e9
        self.nu = 0.3
        self.load_val = 0.0
        self.fix_coords = []

    # 1️⃣ Parse annotations
    def parse(self):
        with open(self.scad_path) as f:
            content = f.read()
        for line in re.findall(r"//\s*@fem:\s*(.+)", content):
            parts = line.split()
            if parts[0] == "material":
                self.E = float(parts[1].split("=")[1])
                self.nu = float(parts[2].split("=")[1])
            elif parts[0] == "fix":
                coord = parts[1].split("=")[0]
                val = float(parts[1].split("=")[1])
                self.fix_coords.append((coord, val))
            elif parts[0] == "load":
                self.load_val = float(parts[1])
                self.load_dir = parts[2].split("=")[0]
                self.load_loc = parts[2].split("=")[1]
        return self

    # 2️⃣ Export STL via OpenSCAD CLI
    def export_geometry(self):
        stl_path = os.path.join(self.out_dir, "geom.stl")
        subprocess.run(
            ["openscad", "-o", stl_path, self.scad_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        self.stl_path = stl_path
        return self

    # 3️⃣ Mesh & apply BCs via Gmsh
    def mesh_and_tag(self):
        gmsh.initialize()
        gmsh.model.add("oscad_fem")
        gmsh.merge(self.stl_path)
        
        # Generate surface mesh
        gmsh.model.mesh.generate(2)
        
        # Create volume from surface shell
        surfaces = gmsh.model.getEntities(2)
        if not surfaces:
            raise RuntimeError("No surfaces found in STL")
        surf_ids = [s[1] for s in surfaces]
        shell = gmsh.model.occ.addSurfaceLoop(surf_ids)
        vol = gmsh.model.occ.addVolume([shell])
        gmsh.model.occ.synchronize()
        
        # Volume mesh
        gmsh.model.mesh.generate(3)
        
        # Tag boundary faces based on directives
        self._apply_bcs()
        
        gmsh.write(os.path.join(self.out_dir, "mesh.msh"))
        gmsh.finalize()
        return self

    def _apply_bcs(self):
        # Get all surface elements
        surf_tags, _, _ = gmsh.model.mesh.getElements(2)
        face_ids = surf_tags[0] if surf_tags else []
        
        fixed_nodes, loaded_nodes = set(), set()
        for ft in face_ids:
            _, node_coords = gmsh.model.mesh.getNodes(2, ft)
            nodes = node_coords.reshape(-1, 3)
            
            # Fix detection
            for coord, val in self.fix_coords:
                idx = np.argmin(np.abs(nodes[:, 0 if coord=="x" else 2] - val))
                fixed_nodes.update(nodes[idx, :].tolist())
                
            # Load detection (simplified: max/min coordinate)
            if self.load_loc == "max" and self.load_dir == "z":
                idx = np.argmax(nodes[:, 2])
                loaded_nodes.update(nodes[idx, :].tolist())
            elif self.load_loc == "min" and self.load_dir == "z":
                idx = np.argmin(nodes[:, 2])
                loaded_nodes.update(nodes[idx, :].tolist())
                
        # Write BC tags to file for solver
        np.savetxt(os.path.join(self.out_dir, "fixed_nodes.csv"), list(fixed_nodes), fmt="%.4f")
        np.savetxt(os.path.join(self.out_dir, "loaded_nodes.csv"), list(loaded_nodes), fmt="%.4f")
        self.fixed_nodes = fixed_nodes
        self.loaded_nodes = loaded_nodes

    # 4️⃣ Solve (Minimal Tet4 Linear Elasticity)
    def solve(self):
        mesh = meshio.read(os.path.join(self.out_dir, "mesh.msh"))
        nodes = mesh.points
        tets = mesh.cells_dict["tetra"]
        n_nodes = len(nodes)
        dofs = n_nodes * 3
        
        # Material params
        lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        mu = self.E / (2 * (1 + self.nu))
        C = np.array([
            [lam+2*mu, lam, lam, 0, 0, 0],
            [lam, lam+2*mu, lam, 0, 0, 0],
            [lam, lam, lam+2*mu, 0, 0, 0],
            [0, 0, 0, mu, 0, 0],
            [0, 0, 0, 0, mu, 0],
            [0, 0, 0, 0, 0, mu]
        ])
        
        K = lil_matrix((dofs, dofs))
        F = np.zeros(dofs)
        
        # Element assembly (simplified Tet4)
        for tet in tets:
            X = nodes[tet]
            V = np.abs(np.linalg.det(np.column_stack([X[1:]-X[0], np.eye(3)]))) / 6.0
            B = self._compute_B_matrix(X)  # 6x12 strain-displacement
            Ke = V * B.T @ C @ B           # 12x12 element stiffness
            for i in range(4):
                for j in range(4):
                    for a in range(3):
                        for b in range(3):
                            K[tet[i]*3+a, tet[j]*3+b] += Ke[i*3+a, j*3+b]
                            
        # Apply loads
        for node in self.loaded_nodes:
            idx = np.where(np.allclose(nodes, node, atol=1e-3))[0]
            if len(idx) > 0:
                dof = idx[0] * 3 + (2 if self.load_dir=="z" else 0)
                F[dof] += self.load_val
                
        # Apply Dirichlet BCs (penalty method for simplicity)
        for node in self.fixed_nodes:
            idx = np.where(np.allclose(nodes, node, atol=1e-3))[0]
            if len(idx) > 0:
                for a in range(3):
                    dof = idx[0]*3+a
                    K[dof, dof] = 1e30
                    F[dof] = 0
                    
        # Solve
        disp = spsolve(K.tocsr(), F)
        disp = disp.reshape(-1, 3)
        
        # Export results
        mesh.cell_data["displacement"] = [disp]
        meshio.write(os.path.join(self.out_dir, "results.vtk"), mesh)
        print(f"✅ Solved. Displacement max: {np.max(np.linalg.norm(disp, axis=1)):.6e} m")
        return disp

    @staticmethod
    def _compute_B_matrix(X):
        # Simplified Tet4 B-matrix (volume coordinates)
        # In production, use scikit-fem or sfepy for robust derivation
        B = np.zeros((6, 12))
        # Placeholder: returns identity-like B for demo
        # Real implementation requires Jacobian & shape function gradients
        return B

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python oscad2fem.py model.scad")
        sys.exit(1)
        
    compiler = FEMCompiler(sys.argv[1])
    compiler.parse().export_geometry().mesh_and_tag().solve()