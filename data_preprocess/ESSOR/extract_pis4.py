import re
import csv
import glob
import os
from tqdm import tqdm

# ========== 正则模板 ==========
energy_patterns = {
    "Nuclear Repulsion Energy": r"Nuclear Repulsion Energy\s*=\s*([-]?\d+\.\d+)",
    "One-Electron Energy": r"One-Electron Energy\s*=\s*([-]?\d+\.\d+)",
    "Two-Electron Energy": r"Two-Electron Energy\s*=\s*([-]?\d+\.\d+)",
    "DFT Exchange-Correlation Energy": r"DFT Exchange-Correlation Energy\s*=\s*([-]?\d+\.\d+)",
    "Total Energy": r"Total Energy\s*=\s*([-]?\d+\.\d+)"
}

orbital_labels = [
    "HOMO-2","HOMO-1","HOMO-0",
    "LUMO+0","LUMO+1","LUMO+2","LUMO+3",
    "HOMO-LUMO gap"
]

dipole_labels = [
    "Dipole X1","Dipole X2","Dipole X3",
    "Dipole Y1","Dipole Y2","Dipole Y3",
    "Dipole Z1","Dipole Z2","Dipole Z3",
    "Dipole Magnitude"
]

dipole_pat = re.compile(
    r"Dipole X\s*:\s*([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s*"
    r"Dipole Y\s*:\s*([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s*"
    r"Dipole Z\s*:\s*([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s*"
    r"Magnitude\s*:\s*([-]?\d+\.\d+)", re.S
)

orbital_pat = re.compile(r"(\d+)A\s+(-?\d+\.\d+)")

# ========== 处理一个文件 ==========
def extract_from_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    data = {"Filename": os.path.basename(path)}

    # Energetics
    for name, pat in energy_patterns.items():
        m = re.search(pat, text)
        data[name] = float(m.group(1)) if m else None

    # Orbitals
    docc_match = re.search(r"DOCC\s*\[\s*(\d+)\s*\]", text)
    if docc_match:
        docc = int(docc_match.group(1))
        all_orbs = {int(num): float(e) for num, e in orbital_pat.findall(text)}

        data["HOMO-2"] = all_orbs.get(docc-2)
        data["HOMO-1"] = all_orbs.get(docc-1)
        data["HOMO-0"] = all_orbs.get(docc)
        data["LUMO+0"] = all_orbs.get(docc+1)
        data["LUMO+1"] = all_orbs.get(docc+2)
        data["LUMO+2"] = all_orbs.get(docc+3)
        data["LUMO+3"] = all_orbs.get(docc+4)

        h = all_orbs.get(docc)
        l = all_orbs.get(docc+1)
        data["HOMO-LUMO gap"] = (l - h) if (h is not None and l is not None) else None
    else:
        for k in orbital_labels:
            data[k] = None

    # Dipole
    m = dipole_pat.search(text)
    if m:
        ex,nx,tx,ey,ny,ty,ez,nz,tz,mag = map(float,m.groups())
        dip = [ex,nx,tx,ey,ny,ty,ez,nz,tz,mag]
        for k,v in zip(dipole_labels,dip):
            data[k] = v
    else:
        for k in dipole_labels:
            data[k] = None

    return data

# ========== 主程序 ==========

rows = [extract_from_file(f"~/dataset/finetune/pce/HOPV15/donor/density/{i}/{i}.out") for i in tqdm(range(344))]

fieldnames = ["Filename"] + list(energy_patterns.keys()) + orbital_labels + dipole_labels

with open("results.csv", "w", newline='', encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


