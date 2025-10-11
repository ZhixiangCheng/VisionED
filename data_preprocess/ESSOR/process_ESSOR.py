import os
import re
import argparse
from tqdm import tqdm
from multiprocessing import Pool
import pandas as pd


def data_extraction(folder):
    name, volume, density, espmin, espmax, overall_surf_area, pos_surf_area, neg_surf_area, overall_ave, pos_ave, neg_ave, Over_var, pos_var, neg_var, nu, product, Pi, MPI, nonpolar_area, polar_area, over_skewness, pos_skewness, neg_skewness, aliemin, aliemax, alie_ave, alie_var, leamin, leamax, lea_ave, lea_var, r2, dipole_moment, quadrupole_moment, octopole_moment, shannon_entropy_density, homo_number, lumo_number, homo, lumo, homo_lumo_gap, odi_homo_1, odi_homo, odi_lumo, odi_lumoadd1, odi_mean, odi_var, farthest_distance, vdW_radius_atom1, vdW_radius_atom2, diameter, mol_radius, length, width, height, mpp, sdp, sphericity = -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1

    try:
        file = os.path.join(folder, 'result.txt')
        # file = "result.txt"

        with open(file, 'r') as f:
            content = f.read()
            lines = content.splitlines()

        # ODI_HOMO_1, ODI_HOMO, ODI_LUMO, ODI_LUMO_Add1, ODI_Mean, ODI_var
        pattern = r'Orbital delocalization index:\s*([\d.]+)'
        odi_values = [float(value) for value in re.findall(pattern, content)]
        try:
            odi_homo_1, odi_homo, odi_lumo, odi_lumoadd1 = odi_values[:4]
        except:
            # if there do not exist ODI_HOMO_1, ODI_LUMO_Add1, then set -1
            odi_homo, odi_lumo = odi_values[:2]
            odi_homo_1, odi_lumoadd1 = -1, -1
        odi_mean = sum(odi_values) / len(odi_values)
        odi_var = (sum((x - odi_mean) ** 2 for x in odi_values) / len(odi_values))

        first = True
        homo, homo_number, lumo, lumo_number, homo_lumo_gap = -1, -1, -1, -1, -1

        for line in lines:
            if 'Orbital' in line and 'HOMO' in line:
                # E_HOMO, HOMO number,
                homo = float(re.search(r'energy:\s+([\d.-]+)', line).group(1))
                homo_number = int(re.search(r'Orbital\s+(\d+)', line).group(1))
            elif 'Orbital' in line and 'LUMO' in line:
                # E_LUMO, LUMO number
                lumo = float(re.search(r'energy:\s+([\d.-]+)', line).group(1))
                lumo_number = int(re.search(r'Orbital\s+(\d+)', line).group(1))
            elif 'HOMO-LUMO gap:' in line:
                # HOMO-LUMO gap
                homo_lumo_gap = float(re.search(r'gap:\s+([\d.-]+)', line).group(1))
            elif 'Farthest distance:' in line:
                # Farthest distance
                farthest_distance = float(re.search(r'---\s+([\d.]+)', line).group(1))
            elif 'vdW radius' in line:
                # vdW radius of Atom1, vdW radius of Atom2
                if first:
                    vdW_radius_atom1 = float(re.search(r':\s+([\d.]+)', line).group(1))
                    first = False
                else:
                    vdW_radius_atom2 = float(re.search(r':\s+([\d.]+)', line).group(1))
            elif ' Diameter of the system' in line:
                # Diameter of the system
                diameter = float(re.search(r'system:\s+([\d.]+)', line).group(1))
            elif ' Radius of the system:' in line:
                mol_radius = float(re.search(r'system:\s+([\d.]+)', line).group(1))
            elif ' Length of the three sides:' in line:
                # Length of the three sides (length, width, height)
                mol_size = list(map(float, re.findall(r'([\d.]+)', line)))
                length, width, height = mol_size[0], mol_size[1], mol_size[2]
            elif " Molecular volume" in line:
                # Molecular volume
                molecular_volume = float(re.search(r'volume:\s+([\d.]+)', line).group(1))
            elif 'Molecular planarity parameter (MPP) is' in line:
                # Molecular planarity parameter (MPP)
                mpp = float(re.search(r'is\s+([\d.]+)', line).group(1))
            elif ' Span of deviation from plane (SDP) is' in line:
                # Span of deviation from plane (SDP)
                sdp = float(re.search(r'is\s+([\d.]+)', line).group(1))
            elif "Magnitude of dipole moment:" in line:
                dipole_moment = float(re.search(r'a.u.\s+([\d.]+)', line).group(1))
            elif "Magnitude: |Q_2|=" in line:
                quadrupole_moment = float(re.search(r'\|Q_2\|=\s+([\d.]+)', line).group(1))
            elif "Magnitude: |Q_3|=" in line:
                octopole_moment = float(re.search(r'\|Q_3\|=\s+([\d.]+)', line).group(1))
            elif "Electronic spatial extent <r^2>" in line:
                r2 = float(re.search(r'<r\^2>:\s+([\d.]+)', line).group(1))
            elif "Sphericity" in line:
                sphericity = float(re.search(r':\s+([\d.]+)', line).group(1))
            elif "Final result: " in line:
                shannon_entropy_density = float(re.search(r'[-+]?\d+(\.\d+)?', line).group())

        partindex = 0
        for idx, line in enumerate(lines):
            if '       ================= Summary of surface analysis =================' in line:
                partindex += 1
                if partindex == 1:

                    # -------------------------------------------------------------------
                    # Volume,  Estimated density,  Minimal value, Maximal value
                    start_idx = idx + 2
                    # print(start_idx)
                    line = lines[start_idx]
                    new_str = line.split('Volume: ')[1]
                    new_str = new_str.split('Bohr^3')[0]
                    volume = float(new_str)

                    line = lines[start_idx + 1]
                    new_str = line.split('(M/V):')[1]
                    new_str = new_str.split('g/cm^3')[0]
                    density = float(new_str)

                    line = lines[start_idx + 2]
                    new_str = line.split(' Minimal value:  ')[1]
                    new_str = new_str.split('kcal/mol   Maximal')[0]
                    espmin = float(new_str)

                    new_str = line.split('Maximal value: ')[1]
                    new_str = new_str.split('kcal/mol')[0]
                    espmax = float(new_str)
                    # -------------------------------------------------------------------

                    # -------------------------------------------------------------------
                    #  Overall surface area, Positive surface area, Negative surface area
                    line = lines[start_idx + 3]
                    new_str = line.split('Overall surface area:')[1]
                    new_str = new_str.split('Bohr^2 ')[0]
                    overall_surf_area = float(new_str)

                    line = lines[start_idx + 4]
                    new_str = line.split('area:')[1]
                    new_str = new_str.split('Bohr^2 ')[0]
                    pos_surf_area = float(new_str)

                    line = lines[start_idx + 5]
                    new_str = line.split('area:')[1]
                    new_str = new_str.split('Bohr^2 ')[0]
                    neg_surf_area = float(new_str)
                    # -------------------------------------------------------------------

                    # -------------------------------------------------------------------
                    # Overall average value, Positive average value, Negative average value
                    line = lines[start_idx + 6]
                    new_str = line.split('value:')[1]
                    new_str = new_str.split('a.u. ')[0]
                    overall_ave = float(new_str)

                    line = lines[start_idx + 7]
                    new_str = line.split('value:')[1]
                    new_str = new_str.split('a.u. ')[0]
                    pos_ave = float(new_str)

                    line = lines[start_idx + 8]
                    new_str = line.split('value:')[1]
                    new_str = new_str.split('a.u.')[0]
                    neg_ave = float(new_str)
                    # -------------------------------------------------------------------

                    # -------------------------------------------------------------------
                    # Overall variance, Positive variance, Negative variance
                    line = lines[start_idx + 9]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    Over_var = float(new_str)

                    line = lines[start_idx + 10]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    pos_var = float(new_str)

                    line = lines[start_idx + 11]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    neg_var = float(new_str)
                    # -------------------------------------------------------------------

                    # -------------------------------------------------------------------
                    # Balance of charges (nu), Product of sigma^2_tot and nu, Internal charge separation (Pi)
                    # Molecular polarity index (MPI), Nonpolar surface area, Polar surface area
                    # Overall skewness, Positive skewness, Negative skewness
                    line = lines[start_idx + 12]
                    new_str = line.split(':')[1]
                    nu = float(new_str)

                    line = lines[start_idx + 13]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    product = float(new_str)

                    line = lines[start_idx + 14]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    Pi = float(new_str)

                    line = lines[start_idx + 15]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('eV')[0]
                    MPI = float(new_str)

                    line = lines[start_idx + 16]
                    new_str = line.split('Angstrom^2  (')[0]
                    new_str = new_str.split(':')[1]
                    nonpolar_area = float(new_str)

                    line = lines[start_idx + 17]
                    new_str = line.split('Angstrom^2  (')[0]
                    new_str = new_str.split(':')[1]
                    polar_area = float(new_str)

                    line = lines[start_idx + 18]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('%)')[0]
                    over_skewness = float(new_str)

                    line = lines[start_idx + 19]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('%)')[0]
                    pos_skewness = float(new_str)

                    line = lines[start_idx + 20]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('%)')[0]
                    neg_skewness = float(new_str)
                    # -------------------------------------------------------------------

                elif partindex == 2:
                    # -------------------------------------------------------------------
                    # Minimum ALIE (Average Localized Ionization Energy), Maximum ALIE, ALIE Average, ALIE Variance
                    start_idx = idx + 4
                    # print(start_idx)
                    line = lines[start_idx]
                    new_str = line.split(' Minimal value:  ')[1]
                    new_str = new_str.split('eV,  ')[0]
                    aliemin = float(new_str)

                    new_str = line.split('Maximal value: ')[1]
                    new_str = new_str.split('eV')[0]
                    aliemax = float(new_str)

                    line = lines[start_idx + 4]
                    new_str = line.split('value:')[1]
                    new_str = new_str.split('a.u. ')[0]
                    alie_ave = float(new_str)

                    line = lines[start_idx + 5]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    alie_var = float(new_str)
                    # -------------------------------------------------------------------

                elif partindex == 3:
                    # -------------------------------------------------------------------
                    # Minimum LEA (Local Electron Affinity), Maximum LEA, LEA Average, LEA Variance
                    start_idx = idx + 4
                    # print(start_idx)
                    line = lines[start_idx]
                    new_str = line.split(' Minimal value:  ')[1]
                    new_str = new_str.split('eV,  ')[0]
                    leamin = float(new_str)

                    new_str = line.split('Maximal value: ')[1]
                    new_str = new_str.split('eV')[0]
                    leamax = float(new_str)

                    line = lines[start_idx + 4]
                    new_str = line.split('value:')[1]
                    new_str = new_str.split('a.u. ')[0]
                    lea_ave = float(new_str)

                    line = lines[start_idx + 7]
                    new_str = line.split(':')[1]
                    new_str = new_str.split('a.u.')[0]
                    lea_var = float(new_str)
                    # -------------------------------------------------------------------
    except:
        pass

    name = folder.split("/")[-1]

    data = [name, volume, density, espmin, espmax, overall_surf_area, pos_surf_area, neg_surf_area, overall_ave,
            pos_ave, neg_ave, pos_var, nu, product, Pi, MPI, nonpolar_area, polar_area,
            over_skewness, pos_skewness, neg_skewness, aliemin, aliemax, alie_ave, leamin, leamax, lea_ave, lea_var, r2,
            dipole_moment, quadrupole_moment, octopole_moment, shannon_entropy_density, homo,
            lumo, homo_lumo_gap, odi_homo_1, odi_homo, odi_lumo, odi_lumoadd1, odi_mean, farthest_distance,
            vdW_radius_atom1, vdW_radius_atom2, diameter, mol_radius, length, width, height, mpp, sdp, sphericity]

    return data


def safe_data_extraction(folder):
    try:
        return data_extraction(folder)
    except Exception as e:
        print(f"Error processing folder: {folder}, Error: {e}")
        return None


def main(args):
    input_dir, output_dir = args.input_dir, args.output_dir
    folders = [f.path for f in os.scandir(input_dir) if f.is_dir()]
    # folders = folders[args.start:args.end]

    name = ['cid']

    esp_related_descriptor = ["Volume(Bohr^3)", "Estimated density(g/cm^3)", "Minimal value(kcal/mol)",
                              "Maximal value(kcal/mol)",
                              "Overall surface area(Bohr^2)", "Positive surface area(Bohr^2)",
                              "Negative surface area(Bohr^2)",
                              "Overall average value(a.u.)", "Positive average value(a.u.)",
                              "Negative average value(a.u.)",
                              "Balance of charges",
                              "Product of sigma^2_tot and nu(a.u.^2)", "Internal charge separation(a.u.)",
                              "Molecular polarity index (a.u.)",
                              "Nonpolar surface area(Angstrom^2)", "Polar surface area(Angstrom^2)", "Overall skewness",
                              "Positive skewness",
                              "Negative skewness"]

    electronic_related_descriptor = ["Minimum ALIE(eV)", "Maximum ALIE(eV)", "ALIE Average(a.u.)",
                                     "Minimum LEA(eV)", "Maximum LEA(eV)",
                                     "LEA Average(a.u.)", "LEA Variance(a.u.^2)", "Electronic spatial extent",
                                     "Magnitude of dipole moment(a.u.)", "|Q_2|", "|Q_3|", "Shannon entropy density"]

    orbit_related_descriptor = ["E_HOMO(a.u)", "E_LUMO(a.u)",
                                "HOMO-LUMO gap(a.u)", "ODI_HOMO_1", "ODI_HOMO",
                                "ODI_LUMO", "ODI_LUMO_Add1", "ODI_Mean"]

    molecular_shape_related_descriptor = ["Farthest distance(Angstrom)", "vdW radius of Atom1(Angstrom)",
                                          "vdW radius of Atom2(Angstrom)",
                                          "Diameter of the system(Angstrom)", "Radius of the system(Angstrom)",
                                          "Length(Angstrom)", "Width(Angstrom)",
                                          "Height(Angstrom)",
                                          "Molecular planarity parameter((Angstrom))",
                                          "Span of deviation from plane((Angstrom))", "Sphericity"]
    descriptor = name + esp_related_descriptor + electronic_related_descriptor + orbit_related_descriptor + molecular_shape_related_descriptor

    with Pool(processes=args.num) as pool:
        data_list = list(tqdm(pool.imap(safe_data_extraction, folders), total=len(folders)))

    # data_list = safe_data_extraction("")

    all_data_df = pd.DataFrame(data_list, columns=descriptor)

    all_data_df.to_csv(f'{output_dir}descriptor.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process ESSOR of EDMol')

    # basic
    parser.add_argument('--start', type=int, default=0, help='start')
    parser.add_argument('--end', type=int, default=1, help='end')
    parser.add_argument('--num', type=int, default=1, help='end')
    parser.add_argument('--input_dir', type=str, default='~/dataset/finetune/pce/HOPV15/donor/density/', help='end')
    parser.add_argument('--output_dir', type=str, default='~/dataset_preprocess/', help='end')

    args = parser.parse_args()
    main(args)
