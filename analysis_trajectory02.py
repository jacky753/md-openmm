from pathlib import Path
import re, math, json, zipfile
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

input_path = Path("/home/yimazaki/workstation/md/trajectory.pdb")
outdir = Path("/home/yimazaki/workstation/md/openmm_insulin_analysis")

def parse_pdb_models(path):
    models = []
    cryst1 = None
    current = []
    in_model = False
    with open(path, "r", errors="replace") as f:
        for line in f:
            rec = line[:6].strip()
            if rec == "CRYST1":
                cryst1 = line.rstrip("\n")
            elif rec == "MODEL":
                in_model = True
                current = []
            elif rec in ("ATOM", "HETATM") and in_model:
                current.append(line.rstrip("\n"))
            elif rec == "ENDMDL":
                if current:
                    models.append(current)
                current = []
                in_model = False
        if current:
            models.append(current)
    return cryst1, models

cryst1, models = parse_pdb_models(input_path)
first = models[0]

def atom_record(line):
    return {
        "name": line[12:16].strip(),
        "resname": line[17:20].strip(),
        "chain": line[21].strip() or " ",
        "resid": line[22:26].strip(),
        "x": float(line[30:38]),
        "y": float(line[38:46]),
        "z": float(line[46:54]),
        "element": line[76:78].strip() if len(line) >= 78 else "",
    }

atoms = [atom_record(l) for l in first]
water = {"HOH", "WAT", "TIP3", "TIP3P", "SOL"}
ions = {"ZN", "NA", "CL", "K", "MG", "CA", "MN", "FE", "CU", "CO", "NI"}

def mask_for_chains(chains, heavy=True):
    m = []
    for a in atoms:
        keep = a["chain"] in chains and a["resname"] not in water and a["resname"] not in ions
        if heavy:
            keep = keep and not a["name"].startswith("H") and a["element"].upper() != "H"
        m.append(keep)
    return m

def coords_from_model(model_lines, mask):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l, keep in zip(model_lines, mask) if keep])

def rg(x):
    return math.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1).mean())

def parse_box_length(cryst1):
    if not cryst1:
        return None
    try:
        return np.array([float(cryst1[6:15]), float(cryst1[15:24]), float(cryst1[24:33])])
    except Exception:
        return None

box = parse_box_length(cryst1)

metrics_csv = outdir / "trajectory_metrics.csv"
metrics_df = pd.read_csv(metrics_csv)

ab_mask = mask_for_chains({"A", "B"})
cd_mask = mask_for_chains({"C", "D"})
a_mask = mask_for_chains({"A"})
b_mask = mask_for_chains({"B"})
c_mask = mask_for_chains({"C"})
d_mask = mask_for_chains({"D"})

ab_rg = []
cd_rg = []
ab_cd_center_raw = []
ab_cd_center_min_image = []
for model in models:
    ab = coords_from_model(model, ab_mask)
    cd = coords_from_model(model, cd_mask)
    ab_rg.append(rg(ab))
    cd_rg.append(rg(cd))
    dvec = cd.mean(axis=0) - ab.mean(axis=0)
    ab_cd_center_raw.append(float(np.linalg.norm(dvec)))
    if box is not None:
        dvec_min = dvec - box * np.round(dvec / box)
        ab_cd_center_min_image.append(float(np.linalg.norm(dvec_min)))
    else:
        ab_cd_center_min_image.append(np.nan)

metrics_df["AB_monomer_heavy_rg_A"] = ab_rg
metrics_df["CD_monomer_heavy_rg_A"] = cd_rg
metrics_df["AB_to_CD_center_distance_raw_A"] = ab_cd_center_raw
metrics_df["AB_to_CD_center_distance_min_image_A"] = ab_cd_center_min_image
metrics_df.to_csv(metrics_csv, index=False)

plt.figure(figsize=(8, 5))
plt.plot(metrics_df["frame"], metrics_df["AB_monomer_heavy_rg_A"], marker="o", label="AB insulin molecule")
plt.plot(metrics_df["frame"], metrics_df["CD_monomer_heavy_rg_A"], marker="o", label="CD insulin molecule")
plt.xlabel("Frame")
plt.ylabel("Monomer radius of gyration (Å)")
plt.title("Insulin monomer radius of gyration")
plt.legend()
plt.tight_layout()
monomer_rg_png = outdir / "monomer_rg_plot.png"
plt.savefig(monomer_rg_png, dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(metrics_df["frame"], metrics_df["AB_to_CD_center_distance_raw_A"], marker="o", label="raw distance")
plt.plot(metrics_df["frame"], metrics_df["AB_to_CD_center_distance_min_image_A"], marker="o", label="minimum-image distance")
plt.xlabel("Frame")
plt.ylabel("AB-CD center distance (Å)")
plt.title("Dimer center distance: raw vs periodic minimum image")
plt.legend()
plt.tight_layout()
pbc_dist_png = outdir / "pbc_dimer_distance_plot.png"
plt.savefig(pbc_dist_png, dpi=200)
plt.close()

# Static 3D C-alpha trace preview, using minimum-image shifted CD near AB for the first frame
def ca_mask_for_chains(chains):
    return [a["chain"] in chains and a["name"] == "CA" and a["resname"] not in water and a["resname"] not in ions for a in atoms]

ca_ab = coords_from_model(models[0], ca_mask_for_chains({"A", "B"}))
ca_cd = coords_from_model(models[0], ca_mask_for_chains({"C", "D"}))
if box is not None:
    shift = -box * np.round((ca_cd.mean(axis=0) - ca_ab.mean(axis=0)) / box)
    ca_cd_display = ca_cd + shift
else:
    ca_cd_display = ca_cd

fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(ca_ab[:, 0], ca_ab[:, 1], ca_ab[:, 2], marker="o", label="chains A+B")
ax.plot(ca_cd_display[:, 0], ca_cd_display[:, 1], ca_cd_display[:, 2], marker="o", label="chains C+D, PBC-shifted")
ax.set_xlabel("x (Å)")
ax.set_ylabel("y (Å)")
ax.set_zlabel("z (Å)")
ax.set_title("First-frame Cα trace, protein only")
ax.legend()
plt.tight_layout()
ca_trace_png = outdir / "first_frame_ca_trace.png"
plt.savefig(ca_trace_png, dpi=200)
plt.close()

# Update summary
summary_json = outdir / "summary.json"
summary = json.loads(summary_json.read_text())
summary.update({
    "box_A": box.tolist() if box is not None else None,
    "note_combined_rg": "The combined protein Rg is inflated by periodic-boundary wrapping; use monomer Rg and minimum-image dimer distance for interpretation.",
    "AB_monomer_rg_mean_A": float(np.mean(ab_rg)),
    "CD_monomer_rg_mean_A": float(np.mean(cd_rg)),
    "AB_CD_center_min_image_mean_A": float(np.mean(ab_cd_center_min_image)),
    "AB_CD_center_raw_mean_A": float(np.mean(ab_cd_center_raw)),
})
summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

# Create ZIP
#zip_path = Path("/mnt/data/openmm_insulin_analysis.zip")
zip_path = Path("/home/yimazaki/workstation/md/openmm_insulin_analysis.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(outdir.iterdir()):
        if p.is_file():
            z.write(p, arcname=p.name)

print("追加解析とZIP作成が完了しました。")
print(f"ZIP: {zip_path}")
print(metrics_df.tail(3).to_string(index=False))


