import shutil
import glob
import os
import psi4
from argparse import ArgumentParser
import logging
import pprint
import time
import sys
from misc_utils import IsEmpty
from rdkit_utils import *
from tqdm import tqdm


class Logger(object):
    def __init__(self, filename=None, level=logging.INFO):
        if filename is not None:
            logging.basicConfig(level=level, filename=filename,
                                format='%(asctime)s - %(levelname)s - %(name)s: %(message)s')
        else:
            logging.basicConfig(level=level, format='%(asctime)s - %(levelname)s - %(name)s: - %(message)s')

        self.filename = filename

    def get_logger(self, name=__name__):
        logger = logging.getLogger(name)
        if self.filename is not None and not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(name)s: %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger


def log_args(filename, args):
    with open(filename, 'a') as out:
        pprint.pprint(vars(args), stream=out)


def GetProcessorTime():
    """Get processor time """
    if sys.version_info[0] >= 3 and sys.version_info[1] >= 3:
        ProcessorTime = time.process_time()
    else:
        ProcessorTime = time.clock()
    return ProcessorTime


def GetFormattedElapsedTime(StartingWallClockTime, StartingProcessorTime):
    ElapsedWallClockTime = time.time() - StartingWallClockTime
    ElapsedProcessorTime = GetProcessorTime() - StartingProcessorTime
    return f"Wallclock: {ElapsedWallClockTime}\tProcess:{ElapsedProcessorTime}"


def ReadMoleculeFromXYZ(FileName, Sanitize=True, RemoveHydrogens=False):
    if not os.path.isfile(FileName):
        raise FileNotFoundError(f"No such file: {FileName}")

    with open(FileName, 'r') as f:
        xyz_block = f.read()

    try:
        mol = Chem.MolFromXYZBlock(xyz_block, sanitize=Sanitize)
        if mol is not None and RemoveHydrogens:
            mol = Chem.RemoveHs(mol)
        return mol
    except Exception as e:
        print(f"Failed to read {FileName}: {e}")
        return None


def SetupPsi4Mol(Psi4Handle, Mol, OptionsInfo, MolCount=None):
    """Setup a Psi4 molecule object."""

    MolGeometry = GetPsi4XYZFormatString(Mol, NoCom=True, NoReorient=True)

    try:
        Psi4Mol = Psi4Handle.geometry(MolGeometry)
    except Exception as ErrMsg:
        Psi4Mol = None
        if not OptionsInfo["QuietMode"]:
            PrintWarning("Failed to create Psi4 molecule from geometry string: %s\n" % ErrMsg)
            MolName = GetMolName(Mol, MolCount)
            PrintWarning("Ignoring molecule: %s" % MolName)

    return Psi4Mol


def SetupReferenceWavefunction(Mol, OptionsInfo):
    Reference = OptionsInfo["Reference"]
    if OptionsInfo["ReferenceAuto"]:
        Reference = 'UHF' if (GetSpinMultiplicity(Mol) > 1) else 'RHF'
    return Reference


def SetupMethodNameAndBasisSet(Mol, OptionsInfo):
    """Setup method name and basis set."""
    MethodName = OptionsInfo["MethodName"]
    if OptionsInfo["MethodNameAuto"]:
        MethodName = "B3LYP"

    BasisSet = OptionsInfo["BasisSet"]
    if OptionsInfo["BasisSetAuto"]:
        BasisSet = "6-31+G**" if IsAtomSymbolPresentInMol(Mol, "S") else "6-31G**"

    return (MethodName, BasisSet)


def JoinMethodNameAndBasisSet(MethodName, BasisSet):
    return MethodName if IsEmpty(BasisSet) else "%s/%s" % (MethodName, BasisSet)


def CalculateSinglePointEnergy(psi4, Molecule, Method, BasisSet, ReturnWaveFunction=False, Quiet=False):
    Status = False
    Energy, WaveFunction = [None] * 2

    try:
        MethodAndBasisSet = JoinMethodNameAndBasisSet(Method, BasisSet)
        if ReturnWaveFunction:
            Energy, WaveFunction = psi4.energy(MethodAndBasisSet, molecule=Molecule, return_wfn=True)
        else:
            Energy = psi4.energy(MethodAndBasisSet, molecule=Molecule, return_wfn=False)
        Status = True
    except Exception as ErrMsg:
        if not Quiet:
            PrintWarning("Failed to calculate energy:\n%s\n" % ErrMsg)

    return (Status, Energy, WaveFunction) if ReturnWaveFunction else (Status, Energy)


def SetupMolPrefix(Mol, MolNum, OptionsInfo):
    MolNamePrefix = ''
    if Mol.HasProp("_Name"):
        MolNamePrefix = re.sub("[^a-zA-Z0-9]", "_", Mol.GetProp("_Name"))

    MolNumPrefix = "Mol%s" % MolNum

    if OptionsInfo["UseMolNumPrefix"] and OptionsInfo["UseMolNamePrefix"]:
        MolPrefix = MolNumPrefix
        if len(MolNamePrefix):
            MolPrefix = "%s_%s" % (MolNumPrefix, MolNamePrefix)
    elif OptionsInfo["UseMolNamePrefix"]:
        MolPrefix = MolNamePrefix if len(MolNamePrefix) else MolNumPrefix
    elif OptionsInfo["UseMolNumPrefix"]:
        MolPrefix = MolNumPrefix

    return MolPrefix


def SetupMolCubeFilesDir(Mol, MolNum, OptionsInfo):
    """Setup a directory for generating cube files for a molecule."""
    MolPrefix = SetupMolPrefix(Mol, MolNum, OptionsInfo)

    CubeFilesDir = "%s_CubeFiles" % (MolPrefix)
    CubeFilesDirPath = os.path.join(os.getcwd(), CubeFilesDir)
    try:
        if os.path.isdir(CubeFilesDir):
            shutil.rmtree(CubeFilesDir)
        os.mkdir(CubeFilesDir)
    except Exception as ErrMsg:
        if not OptionsInfo["QuietMode"]:
            PrintWarning("Failed to create cube files: %s\n" % ErrMsg)
            PrintWarning("Ignoring molecule: %s" % GetMolName(Mol, MolNum))
        return (False, None, None)

    return (True, CubeFilesDir, CubeFilesDirPath)


def GenerateCubeFilesUsingCubeprop(Psi4Handle, WaveFunction, Mol, MolNum, CubeFilesDir, CubeFilesDirPath, OptionsInfo):
    """Generate cube files using cubeprop."""
    Psi4CubeFilesParams = OptionsInfo["Psi4CubeFilesParams"]

    # Generate cube files...
    GridSpacing = Psi4CubeFilesParams["GridSpacing"]
    GridOverage = Psi4CubeFilesParams["GridOverage"]
    IsoContourThreshold = Psi4CubeFilesParams["IsoContourThreshold"]
    try:
        Psi4Handle.set_options({"CUBEPROP_TASKS": ['ESP'],
                                "CUBIC_GRID_SPACING": [GridSpacing, GridSpacing, GridSpacing],
                                "CUBIC_GRID_OVERAGE": [GridOverage, GridOverage, GridOverage],
                                "CUBEPROP_FILEPATH": CubeFilesDirPath,
                                "CUBEPROP_ISOCONTOUR_THRESHOLD": IsoContourThreshold})
        Psi4Handle.cubeprop(WaveFunction)
    except Exception as ErrMsg:
        shutil.rmtree(CubeFilesDir)
        if not OptionsInfo["QuietMode"]:
            PrintWarning("Failed to create cube files: %s\n" % ErrMsg)
            PrintWarning("Ignoring molecule: %s" % GetMolName(Mol, MolNum))
        return (False, None)

    # Collect cube files...
    Psi4CubeFiles = glob.glob(os.path.join(CubeFilesDir, "*.cube"))
    if len(Psi4CubeFiles) == 0:
        shutil.rmtree(CubeFilesDir)
        if not OptionsInfo["QuietMode"]:
            PrintWarning("Failed to create cube files for electrostatic potential...")
            PrintWarning("Ignoring molecule: %s" % GetMolName(Mol, MolNum))
        return (False, None)

    return (True, Psi4CubeFiles)


def GenerateCubeFiles(Psi4Handle, WaveFunction, Mol, MolNum, OptionsInfo):
    """Generate cube files for electrostatic potential."""
    # Setup a temporary local directory to generate cube files...
    Status, CubeFilesDir, CubeFilesDirPath = SetupMolCubeFilesDir(Mol, MolNum, OptionsInfo)
    if not Status:
        return False

    # Generate cube files using psi4.cubeprop...
    Status, Psi4CubeFiles = GenerateCubeFilesUsingCubeprop(Psi4Handle, WaveFunction, Mol, MolNum, CubeFilesDir,
                                                           CubeFilesDirPath, OptionsInfo)
    if not Status:
        return False

    return True


def GenerateMolCubeFiles(Psi4Handle, Psi4Mol, Mol, OptionsInfo, MolNum=None):
    """Generate cube files"""

    #  Setup reference wave function...
    Reference = SetupReferenceWavefunction(Mol, OptionsInfo)
    Psi4Handle.set_options({'Reference': Reference})

    # Setup method name and basis set...
    MethodName, BasisSet = SetupMethodNameAndBasisSet(Mol, OptionsInfo)

    # Calculate single point energy to setup a wavefunction...
    Status, Energy, WaveFunction = CalculateSinglePointEnergy(Psi4Handle, Psi4Mol, MethodName, BasisSet,
                                                              ReturnWaveFunction=True,
                                                              Quiet=OptionsInfo["QuietMode"])

    # Generate cube files...
    GenerateCubeFiles(Psi4Handle, WaveFunction, Mol, MolNum, OptionsInfo)

    # Clean up after Psi4 run...
    Psi4Handle.core.clean()

    return (True)


def starting_generate_ed_info(mols, gridSpacing, save_root, log, args):
    os.chdir(save_root)

    mol_filename = os.path.split(args.mol_path)[-1].split(".")[0]
    Psi4RunParams = {'MemoryInGB': 50, 'NumThreads': 40, 'OutputFile': f'{mol_filename}.out', 'ScratchDir': 'auto',
                     'RemoveOutputFile': True, 'OutputFileSpecified': 'auto'}
    OptionsInfo = {"QuietMode": False, "Reference": "auto", "ReferenceAuto": True,
                   "BasisSet": "auto", "BasisSetAuto": True, "MethodName": "auto", "MethodNameAuto": True,
                   "UseMolNamePrefix": True, "UseMolNumPrefix": True, "QuietMode": False,
                   'Psi4CubeFilesParams': {'GridSpacing': gridSpacing, 'GridOverage': 4.0, 'IsoContourThreshold': 0.85}}

    ################# initializing psi4
    log("\nInitializing Psi4...")
    # set Memory and Number of threads
    Memory = int(Psi4RunParams["MemoryInGB"] * 1024 * 1024 * 1024)
    psi4.core.set_memory_bytes(Memory, True)
    psi4.core.set_num_threads(Psi4RunParams["NumThreads"], quiet=True)
    # set Output file
    OutputFile = Psi4RunParams["OutputFile"]
    if Psi4RunParams["RemoveOutputFile"]:
        if os.path.isfile(OutputFile):
            os.remove(OutputFile)
    psi4.core.set_output_file(OutputFile, True)
    psi4.print_header()

    ################# generating cube files
    log("\nstaring to generate cube files for ed and esp ...")
    (MolCount, ValidMolCount, CubeFilesFailedCount) = [0] * 3
    for Mol in mols:
        MolCount += 1

        # Setup a Psi4 molecule...
        Psi4Mol = SetupPsi4Mol(psi4, Mol, OptionsInfo, MolCount)
        if Psi4Mol is None:
            continue

        ValidMolCount += 1

        CalcStatus = GenerateMolCubeFiles(psi4, Psi4Mol, Mol, OptionsInfo, MolCount)

        if not CalcStatus:
            if not OptionsInfo["QuietMode"]:
                log("Failed to generate cube files for molecule")

            CubeFilesFailedCount += 1
            continue

    log("\nTotal number of molecules: %d" % MolCount)
    log("Number of valid molecules: %d" % ValidMolCount)
    log("Number of molecules failed during generation of cube files: %d" % CubeFilesFailedCount)
    log("Number of ignored molecules: %d" % (MolCount - ValidMolCount + CubeFilesFailedCount))


def run(mol_path, save_root, gridSpacing, args):
    # log
    os.makedirs(args.save_root, exist_ok=True)
    log_filename = f"{args.save_root}/log.txt"
    logger = Logger(log_filename).get_logger()
    log = print if logger is None else logger.info

    log(f"\nStarting time: {time.asctime()}\n")
    WallClockTime, ProcessorTime = time.time(), GetProcessorTime()

    # read molecule
    log(f"\nProcessing file {mol_path}...")
    Sanitize, RemoveHydrogens, StrictParsing = True, False, True
    if mol_path.endswith(".sdf"):
        mols = Chem.SDMolSupplier(mol_path, sanitize=Sanitize, removeHs=RemoveHydrogens, strictParsing=StrictParsing)
    elif mol_path.endswith(".xyz"):
        mols = ReadMoleculeFromXYZ(mol_path, Sanitize=Sanitize, RemoveHydrogens=False)

    # generating ed information
    starting_generate_ed_info(mols, gridSpacing, save_root, log, args)

    # save mol
    shutil.copyfile(args.mol_path, f"{args.save_root}/{os.path.split(args.mol_path)[-1]}")

    log("\nDone\n")
    log("Total time: %s" % GetFormattedElapsedTime(WallClockTime, ProcessorTime))


if __name__ == '__main__':
    parser = ArgumentParser(description='generating ed and esp files in EDMol')

    # basic
    parser.add_argument('--mol_path', type=str, help='path to sdf or xyz')
    parser.add_argument('--save_root', type=str, help='')

    args = parser.parse_args()


    gridSpacing = 0.4

    mol_path = "1.sdf"
    save_root = "/density/1"

    args.mol_path, args.save_root = mol_path, save_root

    run(mol_path, save_root, gridSpacing, args)



