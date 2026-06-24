from pathlib import Path
import re, math, json, html
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#input_path = Path("/mnt/data/trajectory.pdb")
#outdir = Path("/mnt/data/openmm_insulin_analysis")
input_path = Path("/home/yimazaki/workstation/md/trajectory.pdb")
outdir = Path("/home/yimazaki/workstation/md/openmm_insulin_analysis")
outdir.mkdir(exist_ok=True)

# ---------- PDB parser ----------
def parse_pdb_models(path):
    models = []
    current = []
    header_lines = []
    cryst1 = None
    in_model = False
    with open(path, "r", errors="replace") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "CRYST1":
                cryst1 = line.rstrip("\n")
            if rec == "MODEL":
                in_model = True
                current = []
            elif rec in ("ATOM", "HETATM"):
                if not in_model and not models:
                    # single-model PDB fallback
                    in_model = True
                current.append(line.rstrip("\n"))
            elif rec == "ENDMDL":
                if current:
                    models.append(current)
                current = []
                in_model = False
            elif not in_model and len(header_lines) < 100:
                header_lines.append(line.rstrip("\n"))
        if current:
            models.append(current)
    return header_lines, cryst1, models

header_lines, cryst1, models = parse_pdb_models(input_path)
n_models = len(models)
n_atoms_first = len(models[0]) if models else 0

def atom_record(line):
    # PDB fixed-column parser with safe fallbacks
    return {
        "record": line[:6].strip(),
        "serial": line[6:11].strip(),
        "name": line[12:16].strip(),
        "altloc": line[16].strip(),
        "resname": line[17:20].strip(),
        "chain": line[21].strip() or " ",
        "resid": line[22:26].strip(),
        "icode": line[26].strip(),
        "x": float(line[30:38]),
        "y": float(line[38:46]),
        "z": float(line[46:54]),
        "element": line[76:78].strip() if len(line) >= 78 else "",
        "line": line,
    }

first_atoms = [atom_record(l) for l in models[0]]

water_resnames = {"HOH", "WAT", "TIP3", "TIP3P", "SOL"}
ion_resnames = {"NA", "CL", "K", "ZN", "MG", "CA", "MN", "FE", "CU", "CO", "NI"}
protein_mask = [a["resname"] not in water_resnames and a["resname"] not in ion_resnames for a in first_atoms]
protein_ion_mask = [a["resname"] not in water_resnames for a in first_atoms]
protein_heavy_mask = [
    (a["resname"] not in water_resnames and a["resname"] not in ion_resnames and (a["element"].upper() != "H") and not a["name"].startswith("H"))
    for a in first_atoms
]
ca_mask = [
    (a["resname"] not in water_resnames and a["resname"] not in ion_resnames and a["name"] == "CA")
    for a in first_atoms
]
zn_mask = [a["resname"] == "ZN" or a["element"].upper() == "ZN" for a in first_atoms]

def coords_from_model(model_lines, mask):
    coords = []
    for line, keep in zip(model_lines, mask):
        if keep:
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(coords, dtype=float)

ca_coords = np.array([coords_from_model(m, ca_mask) for m in models])
heavy_coords = np.array([coords_from_model(m, protein_heavy_mask) for m in models])
zn_coords = np.array([coords_from_model(m, zn_mask) for m in models])

# ---------- Kabsch alignment and metrics ----------
def kabsch_align(P, Q):
    """
    Return P aligned onto Q.
    P, Q: shape (N,3)
    """
    P_cent = P.mean(axis=0)
    Q_cent = Q.mean(axis=0)
    P0 = P - P_cent
    Q0 = Q - Q_cent
    C = P0.T @ Q0
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    U = V @ D @ Wt
    return P0 @ U + Q_cent

def rmsd(P, Q):
    diff = P - Q
    return math.sqrt((diff * diff).sum() / len(P))

ref_ca = ca_coords[0]
ref_heavy = heavy_coords[0]

ca_rmsd = []
heavy_rmsd = []
rg_ca = []
rg_heavy = []
for i in range(n_models):
    aligned_ca = kabsch_align(ca_coords[i], ref_ca)
    ca_rmsd.append(rmsd(aligned_ca, ref_ca))
    
    # Use CA alignment transform approximately for heavy is more complex;
    # here do heavy atom self-alignment for a stable protein-heavy RMSD.
    aligned_heavy = kabsch_align(heavy_coords[i], ref_heavy)
    heavy_rmsd.append(rmsd(aligned_heavy, ref_heavy))
    
    c = ca_coords[i]
    rg_ca.append(math.sqrt(((c - c.mean(axis=0))**2).sum(axis=1).mean()))
    h = heavy_coords[i]
    rg_heavy.append(math.sqrt(((h - h.mean(axis=0))**2).sum(axis=1).mean()))

# RMSF per C-alpha atom/residue after aligning each frame to reference
aligned_ca_all = np.array([kabsch_align(ca_coords[i], ref_ca) for i in range(n_models)])
mean_ca = aligned_ca_all.mean(axis=0)
rmsf_ca = np.sqrt(((aligned_ca_all - mean_ca)**2).sum(axis=2).mean(axis=0))

# residue labels for CA atoms
ca_atoms = [a for a, keep in zip(first_atoms, ca_mask) if keep]
residue_labels = [f"{a['chain']}:{a['resname']}{a['resid']}" for a in ca_atoms]
residue_chain = [a["chain"] for a in ca_atoms]
residue_number = list(range(1, len(ca_atoms)+1))

# Chain / residue summary
seen_res = set()
residues = []
for a in first_atoms:
    key = (a["chain"], a["resid"], a["icode"], a["resname"])
    if key not in seen_res:
        seen_res.add(key)
        residues.append(key)

res_counts = Counter(r[3] for r in residues)
chain_res_counts = Counter()
chain_atom_counts_nonwater = Counter()
for ch, resid, icode, rn in residues:
    if rn not in water_resnames and rn not in ion_resnames:
        chain_res_counts[ch] += 1
for a in first_atoms:
    if a["resname"] not in water_resnames:
        chain_atom_counts_nonwater[a["chain"]] += 1

n_waters = res_counts.get("HOH", 0) + res_counts.get("WAT", 0)
n_zn = res_counts.get("ZN", 0)
n_protein_res = sum(chain_res_counts.values())
n_ca = len(ca_atoms)
n_heavy = len([1 for a, keep in zip(first_atoms, protein_heavy_mask) if keep])

# Chain COM distances: AB vs CD if present
def mask_for_chains(chains, include_heavy=True):
    m = []
    for a in first_atoms:
        keep = (a["chain"] in chains and a["resname"] not in water_resnames and a["resname"] not in ion_resnames)
        if include_heavy:
            keep = keep and (a["element"].upper() != "H") and not a["name"].startswith("H")
        m.append(keep)
    return m

ab_mask = mask_for_chains({"A", "B"})
cd_mask = mask_for_chains({"C", "D"})
ab_cd_dist = None
if any(ab_mask) and any(cd_mask):
    ab_cd_dist = []
    for m in models:
        ab = coords_from_model(m, ab_mask)
        cd = coords_from_model(m, cd_mask)
        ab_cd_dist.append(float(np.linalg.norm(ab.mean(axis=0) - cd.mean(axis=0))))

# Zn distance if two zinc atoms
zn_zn_dist = None
if zn_coords.shape[1] >= 2:
    zn_zn_dist = [float(np.linalg.norm(frame[0] - frame[1])) for frame in zn_coords]

# ---------- Save protein-only trajectory ----------
protein_pdb_path = outdir / "trajectory_protein_zn_only.pdb"
with open(protein_pdb_path, "w") as out:
    out.write("REMARK Protein/ion-only trajectory extracted from uploaded OpenMM PDB\n")
    if cryst1:
        out.write(cryst1 + "\n")
    for i, model in enumerate(models, 1):
        out.write(f"MODEL     {i:4d}\n")
        for line, keep in zip(model, protein_ion_mask):
            if keep:
                out.write(line + "\n")
        out.write("ENDMDL\n")
    out.write("END\n")

# First model protein-only PDB
first_model_path = outdir / "first_frame_protein_zn_only.pdb"
with open(first_model_path, "w") as out:
    out.write("REMARK First frame protein/ion-only structure extracted from uploaded OpenMM PDB\n")
    if cryst1:
        out.write(cryst1 + "\n")
    for line, keep in zip(models[0], protein_ion_mask):
        if keep:
            out.write(line + "\n")
    out.write("END\n")

# ---------- Save CSV ----------
metrics_df = pd.DataFrame({
    "frame": np.arange(1, n_models+1),
    "ca_rmsd_A": ca_rmsd,
    "protein_heavy_rmsd_A": heavy_rmsd,
    "ca_rg_A": rg_ca,
    "protein_heavy_rg_A": rg_heavy,
})
if ab_cd_dist is not None:
    metrics_df["AB_to_CD_center_distance_A"] = ab_cd_dist
if zn_zn_dist is not None:
    metrics_df["Zn_to_Zn_distance_A"] = zn_zn_dist

metrics_csv = outdir / "trajectory_metrics.csv"
metrics_df.to_csv(metrics_csv, index=False)

rmsf_df = pd.DataFrame({
    "ca_index": np.arange(1, len(rmsf_ca)+1),
    "residue": residue_labels,
    "chain": residue_chain,
    "rmsf_A": rmsf_ca,
})
rmsf_csv = outdir / "ca_rmsf_per_residue.csv"
rmsf_df.to_csv(rmsf_csv, index=False)

# ---------- Plots ----------
plt.figure(figsize=(8, 5))
plt.plot(metrics_df["frame"], metrics_df["ca_rmsd_A"], marker="o", label="Cα RMSD")
plt.plot(metrics_df["frame"], metrics_df["protein_heavy_rmsd_A"], marker="o", label="protein heavy-atom RMSD")
plt.xlabel("Frame")
plt.ylabel("RMSD to frame 1 (Å)")
plt.title("Insulin trajectory RMSD")
plt.legend()
plt.tight_layout()
rmsd_png = outdir / "rmsd_plot.png"
plt.savefig(rmsd_png, dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(metrics_df["frame"], metrics_df["ca_rg_A"], marker="o", label="Cα Rg")
plt.plot(metrics_df["frame"], metrics_df["protein_heavy_rg_A"], marker="o", label="protein heavy-atom Rg")
plt.xlabel("Frame")
plt.ylabel("Radius of gyration (Å)")
plt.title("Insulin trajectory radius of gyration")
plt.legend()
plt.tight_layout()
rg_png = outdir / "rg_plot.png"
plt.savefig(rg_png, dpi=200)
plt.close()

plt.figure(figsize=(12, 5))
plt.plot(rmsf_df["ca_index"], rmsf_df["rmsf_A"], marker="o", markersize=3)
plt.xlabel("Cα residue index across chains A-D")
plt.ylabel("Cα RMSF (Å)")
plt.title("Cα RMSF per residue")
# Add chain boundary vertical lines
boundaries = []
last = residue_chain[0] if residue_chain else None
for idx, ch in enumerate(residue_chain, 1):
    if ch != last:
        boundaries.append(idx - 0.5)
        last = ch
for b in boundaries:
    plt.axvline(b, linestyle="--", linewidth=0.8)
plt.tight_layout()
rmsf_png = outdir / "rmsf_plot.png"
plt.savefig(rmsf_png, dpi=200)
plt.close()

if ab_cd_dist is not None or zn_zn_dist is not None:
    plt.figure(figsize=(8, 5))
    if ab_cd_dist is not None:
        plt.plot(metrics_df["frame"], metrics_df["AB_to_CD_center_distance_A"], marker="o", label="AB-CD center distance")
    if zn_zn_dist is not None:
        plt.plot(metrics_df["frame"], metrics_df["Zn_to_Zn_distance_A"], marker="o", label="Zn-Zn distance")
    plt.xlabel("Frame")
    plt.ylabel("Distance (Å)")
    plt.title("Dimer / zinc distances")
    plt.legend()
    plt.tight_layout()
    distance_png = outdir / "distance_plot.png"
    plt.savefig(distance_png, dpi=200)
    plt.close()
else:
    distance_png = None

# ---------- Interactive 3Dmol viewer HTML ----------
pdb_text = protein_pdb_path.read_text()
escaped_pdb_js = json.dumps(pdb_text)
viewer_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>OpenMM Insulin trajectory viewer</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; }}
    #viewer {{ width: 100vw; height: 82vh; position: relative; }}
    .panel {{ padding: 12px 16px; line-height: 1.5; }}
    button {{ margin-right: 8px; padding: 6px 10px; }}
  </style>
</head>
<body>
<div class="panel">
  <b>OpenMM insulin trajectory viewer</b><br>
  Protein + Zn only. Water was removed for faster display. 
  Use mouse drag to rotate, wheel to zoom.
  <br>
  <button onclick="animateTrajectory()">Animate</button>
  <button onclick="stopAnimation()">Stop</button>
  <button onclick="showCartoon()">Cartoon</button>
  <button onclick="showSticks()">Sticks</button>
  <button onclick="showZn()">Show Zn spheres</button>
</div>
<div id="viewer"></div>
<script>
const pdbData = {escaped_pdb_js};
let viewer = $3Dmol.createViewer("viewer", {{backgroundColor: "white"}});
viewer.addModelsAsFrames(pdbData, "pdb");
function baseStyle() {{
  viewer.setStyle({{}}, {{}});
  viewer.setStyle({{resn: "ZN"}}, {{sphere: {{radius: 0.8}}}});
  viewer.zoomTo();
  viewer.render();
}}
function showCartoon() {{
  viewer.setStyle({{}}, {{}});
  viewer.setStyle({{hetflag:false}}, {{cartoon: {{}}}});
  viewer.setStyle({{resn:"ZN"}}, {{sphere: {{radius: 0.8}}}});
  viewer.zoomTo();
  viewer.render();
}}
function showSticks() {{
  viewer.setStyle({{}}, {{}});
  viewer.setStyle({{hetflag:false}}, {{stick: {{radius: 0.15}}}});
  viewer.setStyle({{resn:"ZN"}}, {{sphere: {{radius: 0.8}}}});
  viewer.zoomTo();
  viewer.render();
}}
function showZn() {{
  viewer.addStyle({{resn:"ZN"}}, {{sphere: {{radius: 1.2}}}});
  viewer.render();
}}
function animateTrajectory() {{
  viewer.animate({{loop: "forward", reps: 0, interval: 350}});
}}
function stopAnimation() {{
  viewer.stopAnimate();
}}
showCartoon();
</script>
</body>
</html>
"""
viewer_path = outdir / "trajectory_viewer.html"
viewer_path.write_text(viewer_html)

# ---------- Summary tables ----------
summary = {
    "input_file": str(input_path),
    "n_models_frames": n_models,
    "atoms_per_frame": n_atoms_first,
    "total_residues_including_water": len(residues),
    "water_molecules": n_waters,
    "protein_residues": n_protein_res,
    "protein_ca_atoms": n_ca,
    "protein_heavy_atoms": n_heavy,
    "zinc_atoms": n_zn,
    "nonwater_chain_atom_counts": dict(chain_atom_counts_nonwater),
    "protein_chain_residue_counts": dict(chain_res_counts),
    "ca_rmsd_last_A": float(ca_rmsd[-1]),
    "ca_rmsd_max_A": float(max(ca_rmsd)),
    "heavy_rmsd_last_A": float(heavy_rmsd[-1]),
    "heavy_rmsd_max_A": float(max(heavy_rmsd)),
    "ca_rg_mean_A": float(np.mean(rg_ca)),
    "heavy_rg_mean_A": float(np.mean(rg_heavy)),
    "highest_ca_rmsf_residues": rmsf_df.sort_values("rmsf_A", ascending=False).head(10).to_dict(orient="records"),
}
summary_json = outdir / "summary.json"
summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

print("解析が完了しました。")
print(json.dumps(summary, indent=2, ensure_ascii=False))

