import numpy as np
import pyscf 
print(pyscf.__file__)  # Shows where PySCF is installed
print(dir(pyscf)) 
from math import acos, degrees
from pyscf import gto, scf
from pyscf import geomopt  
from rdkit import Chem
from rdkit.Chem import AllChem
from pyscf import gto
import SDF

def dist(a, b):
    return np.linalg.norm(a - b)

def angle(a, b, c):
    # angle ABC with vertex at B
    v1 = a - b
    v2 = c - b
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return degrees(acos(np.clip(cosang, -1.0, 1.0)))

# build the molecule here

mols = Chem.SDMolSupplier("SDF/caffeine.sdf", removeHs=False)
mol_rd = mols[0]
if mol_rd.GetNumConformers() == 0:
    AllChem.EmbedMolecule(mol_rd)
    AllChem.UFFOptimizeMolecule(mol_rd)

conf = mol_rd.GetConformer()
atoms = []
for i, atom in enumerate(mol_rd.GetAtoms()):
    p = conf.GetAtomPosition(i)
    atoms.append((atom.GetSymbol(), (p.x, p.y, p.z)))

mol = gto.Mole()
mol.atom = atoms
mol.basis = '6-31g*' 
mol.unit  = 'Angstrom'
mol.spin  = 0          # singlet or unpaired?
mol.build()

# hartree fock solver its better this way
mf = scf.RHF(mol).density_fit()  # density needed for speed of bonding
mf.conv_tol = 1e-9
mf.verbose = 4

#geometry optimization
try:
    from pyscf.geomopt.berny_solver import optimize
except Exception:
    from pyscf.geomopt.geometric_solver import optimize
mol_eq = optimize(mf)

coords = mol_eq.atom_coords()  # Angstrom
labels = [a[0] for a in mol_eq._atom]
O, H1, H2 = coords[0], coords[1], coords[2]

oh1 = dist(O, H1)
oh2 = dist(O, H2)
hoh = angle(H1, O, H2)

print("\n Water Geometry (Å) ")
for i, (lbl, xyz) in enumerate(zip(labels, coords)):
    print(f"{i:2d}  {lbl:2s}  {xyz[0]:9.5f}  {xyz[1]:9.5f}  {xyz[2]:9.5f}")

print(f"\nO–H1: {oh1:.4f} Å   O–H2: {oh2:.4f} Å   ∠H–O–H: {hoh:.2f}°")
print(f"Total HF energy: {mf.e_tot:.10f} Hartree")

from pyscf.tools import molden
mf_eq = scf.RHF(mol_eq).density_fit()
mf_eq.conv_tol = 1e-9
mf_eq.kernel()

def moldensave(name):
    molden.from_scf(mf_eq, name)
    print(f"Wrote {name}")

moldensave("water2.molden")