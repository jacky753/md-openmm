from openmm.app import *
from openmm import *
from openmm.unit import *

import sys



# PDBファイル読み込み
#pdb = PDBFile("insulin.pdb")
pdb = PDBFile("4INS.pdb")


# Force Field
forcefield = ForceField(
    'amber14-all.xml',
    'amber14/tip3pfb.xml'
)

# Modeller
modeller = Modeller(pdb.topology, pdb.positions)

# =========================
# まず水素を追加
# =========================
modeller.addHydrogens(forcefield)

# =========================
# 次に水を追加
# =========================
modeller.addSolvent(
    forcefield,
    model='tip3p',
    padding=1.0*nanometers
)

# System作成
system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometers,
    constraints=HBonds
)

# Integrator
integrator = LangevinMiddleIntegrator(
    300*kelvin,
    1/picosecond,
    0.002*picoseconds
)

# Simulation
simulation = Simulation(
    modeller.topology,
    system,
    integrator
)

simulation.context.setPositions(modeller.positions)

# Energy minimization
print("Minimizing...")
simulation.minimizeEnergy()

# Reporter
simulation.reporters.append(
    PDBReporter('trajectory.pdb', 1000)
)

simulation.reporters.append(
    StateDataReporter(
        sys.stdout,#stdout,
        1000,
        step=True,
        potentialEnergy=True,
        temperature=True
    )
)

# Run
print("Running...")
simulation.step(10000)

print("Done")

