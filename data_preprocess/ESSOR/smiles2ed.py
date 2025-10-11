import os
import pickle
import shutil
import argparse
import traceback
import subprocess
import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
from multiprocessing import Pool
from xtb import prepare_xtb_input, run_xtb


def mol2sdf(m3d, sdf_save_path):
    Chem.MolToMolFile(m3d, sdf_save_path)

def generate_3d_comformer(smiles, sdf_save_path, mmffVariant="MMFF94", randomSeed=0, maxIters=5000, increment=2, optim_count=10, save_force=False):
    count = 0
    while count < optim_count:
        try:
            m = Chem.MolFromSmiles(smiles)
            m3d = Chem.AddHs(m)
            if save_force:
                try:
                    AllChem.EmbedMolecule(m3d, randomSeed=randomSeed)
                    res = AllChem.MMFFOptimizeMolecule(m3d, mmffVariant=mmffVariant, maxIters=maxIters)
                    m3d = Chem.RemoveHs(m3d)
                except:
                    # m3d = Chem.RemoveHs(m3d)
                    print("forcing saving molecule which can't be optimized ...")
                    mol2sdf(m3d, sdf_save_path)
            else:
                AllChem.EmbedMolecule(m3d, randomSeed=randomSeed)
                res = AllChem.MMFFOptimizeMolecule(m3d, mmffVariant=mmffVariant, maxIters=maxIters)
                # m3d = Chem.RemoveHs(m3d)
        except Exception as e:
            traceback.print_exc()
        if res == 1:
            maxIters = maxIters * increment
            count += 1
            continue
        mol2sdf(m3d, sdf_save_path)
    if save_force:
        print("forcing saving molecule without convergence ...")
        mol2sdf(m3d, sdf_save_path)


def get_atom_poses(mol, conf):
    """tbd"""
    atom_poses = []
    for i, atom in enumerate(mol.GetAtoms()):
        if atom.GetAtomicNum() == 0:
            return [[0.0, 0.0, 0.0]] * len(mol.GetAtoms())
        pos = conf.GetAtomPosition(i)
        atom_poses.append([pos.x, pos.y, pos.z, atom.GetSymbol()])
    return atom_poses


def get_MMFF_atom_poses(smiles, numConfs=None, mmffVariant="MMFF94", randomSeed=0, maxIters=5000, return_energy=False):
    mol = Chem.MolFromSmiles(smiles)

    """the atoms of mol will be changed in some cases."""
    try:
        new_mol = Chem.AddHs(mol)
        res = AllChem.EmbedMultipleConfs(new_mol, numConfs=numConfs, randomSeed=randomSeed)
        ### MMFF generates multiple conformations
        res = AllChem.MMFFOptimizeMoleculeConfs(new_mol, mmffVariant=mmffVariant, maxIters=maxIters)
        # new_mol = Chem.RemoveHs(new_mol)
        index = np.argmin([x[1] for x in res])
        energy = res[index][1]
        conf = new_mol.GetConformer(id=int(index))
    except:
        new_mol = mol
        AllChem.Compute2DCoords(new_mol)
        energy = 0
        conf = new_mol.GetConformer()

    atom_poses = get_atom_poses(new_mol, conf)
    if return_energy:
        return new_mol, atom_poses, energy
    else:
        return new_mol, atom_poses


def get_density_esp(output_dir, coordinates):
    # Generate model.input by xtb, GFN2-xTB
    xtb_input_file_path = os.path.join(output_dir, 'input.xtb')
    prepare_xtb_input(coordinates, xtb_input_file_path)

    output_dir = os.path.abspath(output_dir)
    xtb_exec_path = shutil.which('xtb')
    run_xtb(xtb_exec_path, xtb_input_file_path, output_dir, molden=True, esp=False)

    # Now, the folder should exist molden.input, and use Multiwfn to generate density.cube and totesp.cube
    molden_input_path = os.path.join(output_dir, 'molden.input')

    assert os.path.exists(molden_input_path)

    input_stream_command = [5, 1, 1, 2, 0, 5, 12, 1, 2, "q"]
    input_stream = "\n".join(list(map(str, input_stream_command)))

    script_content = f"cd {output_dir} && Multiwfn_noGUI {molden_input_path} > /dev/null 2>&1\n"
    subprocess.run(script_content, shell=True, input=input_stream, text=True)


def run_pymol_script(density_esp_dir, pml_filepath, save_path):
    sdf_filepath = os.path.join(density_esp_dir, 'xtbtopo.mol')

    density_filepath = os.path.join(density_esp_dir, 'density.cube')
    esp_filepath = os.path.join(density_esp_dir, 'totesp.cube')

    # 构建 PyMOL 脚本命令
    pymol_commands = f"""reinitialize;
bg_color white;
set ray_opaque_background, on;
set mesh_quality, 2;
set mesh_width, 0.50;
set surface_quality, 2;
set transparency, 0.40;
load {sdf_filepath}, Mol1.Molecule.Molecule;
hide everything, Mol1.Molecule.Molecule;
util.cbag Mol1.Molecule.Molecule;
show sticks, Mol1.Molecule.Molecule;
set stick_radius, 0.1, Mol1.Molecule.Molecule;
hide (Mol1.Molecule.Molecule and hydro);
disable Mol1.Molecule.Molecule;
load {sdf_filepath}, Mol1.Molecule.BallAndStick;
bg_color white;
hide everything, Mol1.Molecule.BallAndStick;
util.cbag Mol1.Molecule.BallAndStick;
show sphere, Mol1.Molecule.BallAndStick;
show sticks, Mol1.Molecule.BallAndStick;
set sphere_scale, 0.25, Mol1.Molecule.BallAndStick;
set stick_radius, 0.1, Mol1.Molecule.BallAndStick;
hide (Mol1.Molecule.BallAndStick and hydro);
enable Mol1.Molecule.BallAndStick;
group Mol1.Molecule, Mol1.Molecule.Molecule Mol1.Molecule.BallAndStick;
enable Mol1.Molecule;
group Mol1.Molecule, open;
load {esp_filepath}, Mol1.ESP.Cube;
disable Mol1.ESP.Cube;
ramp_new Mol1.ESP.Legend, Mol1.ESP.Cube, [-0.08,0.0,0.08], [red,white,blue];
disable Mol1.ESP.Legend;
load {density_filepath}, Mol1.ESP.On_Total_Density.Cube;
disable Mol1.ESP.On_Total_Density.Cube;
isomesh Mol1.ESP.On_Total_Density.Mesh, Mol1.ESP.On_Total_Density.Cube, 0.05;
set mesh_color, Mol1.ESP.Legend, Mol1.ESP.On_Total_Density.Mesh;
disable Mol1.ESP.On_Total_Density.Mesh;
isosurface Mol1.ESP.On_Total_Density.Surface, Mol1.ESP.On_Total_Density.Cube, 0.05;
set surface_color, Mol1.ESP.Legend, Mol1.ESP.On_Total_Density.Surface;
enable Mol1.ESP.On_Total_Density.Surface;
zoom;
enable Mol1.ESP.On_Total_Density;
png {save_path}/x_0.png, width=224, height=224;
turn x, 90;
png {save_path}/x_90.png, width=224, height=224;
turn x, 90;
png {save_path}/x_180.png, width=224, height=224;
turn x, 90;
png {save_path}/x_-90.png, width=224, height=224;
turn x, 90;
turn y, 90;
png {save_path}/y_90.png, width=224, height=224;
turn y, 90;
turn y, 90;
png {save_path}/y_-90.png, width=224, height=224;
"""

    with open(pml_filepath, 'w') as file:
        file.write(pymol_commands)


def run_command(pml_filepath):


    cmd = ['pymol', '-cq', '-d', f"run {pml_filepath}"]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    process.communicate()


def compute_density_esp(data_root, index, coordinates):
    density_esp_dir = f"{data_root}/density/"

    density_esp_dir = os.path.join(density_esp_dir, str(index))

    if not os.path.exists(density_esp_dir):
        os.makedirs(density_esp_dir, exist_ok=True)

    # Generated molden.input by xtb, density.cube and totesp.cube by Multiwfn
    density_filepath = os.path.join(density_esp_dir, 'density.cube')
    esp_filepath = os.path.join(density_esp_dir, 'totesp.cube')
    flag1, flag2 = os.path.exists(density_filepath), os.path.exists(esp_filepath)

    # if computer .cub, then not execute get_density_esp
    if not flag1 and not flag2:
        get_density_esp(density_esp_dir, coordinates)

    # prepare pml for pymol
    pml_dir = os.path.join(f"{data_root}/pml/", f"{index}.pml")
    save_path = os.path.join(f"{data_root}/video/", str(index))

    if not os.path.exists(f"{data_root}/pml/"):
        os.makedirs(f"{data_root}/pml/", exist_ok=True)

    if not os.path.exists(save_path):
        os.makedirs(save_path, exist_ok=True)

    # if there not exists .pml, then execute run_pymol_script, and get .pml
    if not os.path.exists(pml_dir):
        run_pymol_script(density_esp_dir, pml_dir, save_path)

    density_filepath_raw = os.path.join(density_esp_dir, 'density.cub')
    esp_filepath_raw = os.path.join(density_esp_dir, 'totesp.cub')

    density_filepath = os.path.join(density_esp_dir, 'density.cube')
    esp_filepath = os.path.join(density_esp_dir, 'totesp.cube')

    commands = [
        f"mv -f {density_filepath_raw} {density_filepath}",
        f"mv -f {esp_filepath_raw} {esp_filepath}"
    ]

    # 逐个执行命令
    for cmd in commands:
        subprocess.run(cmd, shell=True)

    # run pymol, get density video
    run_command(pml_dir)


def process_smiles2density(index_smiles):
    data_root, index, smiles = index_smiles
    # smiles -> 3D conformer with 3D coordinates
    mol, coordinates = get_MMFF_atom_poses(smiles, numConfs=500)

    compute_density_esp(data_root, index, coordinates)


def smiles2density(args):
    data = pd.read_csv(f"{args.data_root}/{args.dataset}.csv")

    smiles_list = data["smiles"].tolist()

    if args.end is None or args.end > len(smiles_list):
        args.end = len(smiles_list)

    indexed_smiles = [(args.data_root, index, smiles) for index, smiles in enumerate(smiles_list[args.start:args.end])]

    try:
        with Pool(processes=args.num) as pool:
            list(tqdm(pool.imap(process_smiles2density, indexed_smiles), total=len(indexed_smiles)))
    except:
        pass


def main(args):
    args.data_root = f'~/dataset/finetune/pce/{args.dataset}'
    if not os.path.exists(args.data_root):
        os.makedirs(args.data_root, exist_ok=True)

    # if we have no 3D conformer structure, we can use MMFF94 to generate coarse 3D structure.
    smiles2density(args)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Electron density image generate')

    # basic
    parser.add_argument('--start', type=int, default=0, help='start')
    parser.add_argument('--end', type=int, default=None, help='end')
    parser.add_argument('--num', type=int, default=4, help='pool num')
    parser.add_argument('--dataset', type=str, default="HOPV15", help='dataset name, eg. HOPV15, OPEP2')

    args = parser.parse_args()
    main(args)
