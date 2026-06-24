from openmm.app import *
from openmm import *
from openmm.unit import *

from sys import stdout

# =========================
# PDB 読み込み
# =========================

pdb = PDBFile("4INS.pdb")

# =========================
# Force Field
# =========================

forcefield = ForceField(
    'amber14-all.xml',
    'amber14/tip3pfb.xml'
)

# =========================
# 水分子追加
# =========================

modeller = Modeller(pdb.topology, pdb.positions)

modeller.addSolvent(
    forcefield,
    model='tip3p',
    padding=1.0 * nanometer
)

# =========================
# System 作成
# =========================

system = forcefield.createSystem(
    modeller.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0 * nanometer,
    constraints=HBonds
)

# =========================
# Integrator
# =========================

integrator = LangevinMiddleIntegrator(
    300 * kelvin,
    1 / picosecond,
    0.004 * picoseconds
)

# =========================
# Simulation
# =========================

simulation = Simulation(
    modeller.topology,
    system,
    integrator
)

simulation.context.setPositions(modeller.positions)

# =========================
# エネルギー最小化
# =========================

print("Minimizing energy...")
simulation.minimizeEnergy()

# =========================
# 初速度付与
# =========================

simulation.context.setVelocitiesToTemperature(
    300 * kelvin
)

# =========================
# Reporter
# =========================

simulation.reporters.append(
    DCDReporter("trajectory.dcd", 1000)
)

simulation.reporters.append(
    PDBReporter("output.pdb", 1000)
)

simulation.reporters.append(
    StateDataReporter(
        stdout,
        1000,
        step=True,
        potentialEnergy=True,
        temperature=True,
        density=True
    )
)

# =========================
# MD 実行
# =========================

print("Running MD...")

simulation.step(50000)

print("Finished.")

