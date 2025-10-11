import re

from rdkit import Chem

from misc_utils import PrintWarning, PrintInfo


def GetMolName(Mol, MolNum=None):
    MolName = ''
    if Mol.HasProp("_Name"):
        MolName = Mol.GetProp("_Name")

    if not len(MolName):
        if MolNum is not None:
            MolName = "Mol%d" % MolNum

    return MolName


def IsAtomSymbolPresentInMol(Mol, AtomSymbol, IgnoreCase=True):
    for Atom in Mol.GetAtoms():
        Symbol = Atom.GetSymbol()
        if IgnoreCase:
            if re.match("^%s$" % AtomSymbol, Symbol, re.I):
                return True
        else:
            if re.match("^%s$" % AtomSymbol, Symbol):
                return True

    return False


def GetFormalCharge(Mol, CheckMolProp=True):
    Name = 'FormalCharge'
    if (CheckMolProp and Mol.HasProp(Name)):
        FormalCharge = Mol.GetProp(Name)
        Values = FormalCharge.split()
        if len(Values) > 1:
            PrintWarning(
                "rdkit_utils.GetFormalCharge: Molecule property, %s, contains multiple values, %s. Formal charge corresponds to sum of the specified values..." % (
                Name, FormalCharge))
            FormalCharge = 0.0
            for Value in Values:
                FormalCharge += float(Value)
            FormalCharge = int(FormalCharge)
        else:
            FormalCharge = int(float(FormalCharge))
    else:
        FormalCharge = CalculateFormalCharge(Mol)

    return int(FormalCharge)


def CalculateFormalCharge(Mol):
    return int(Chem.GetFormalCharge(Mol))


def _SetFormalChargesForPsi4XYZFormatString(Mol, FragMols, FormalCharge, CheckFragments):
    """Setup formal charges for Psi4 XYZ format string. """

    if not CheckFragments:
        if re.match("^auto$", FormalCharge, re.I):
            MolFormalCharge = GetFormalCharge(Mol)
        else:
            MolFormalCharge = int(FormalCharge)
        return [MolFormalCharge]

    FragMolsCount = len(FragMols)
    FormalCharges = [None] * FragMolsCount

    if re.match("^auto$", FormalCharge, re.I):
        PropName = "FormalCharge"
        if Mol.HasProp(PropName):
            FormalCharge = Mol.GetProp(PropName)
            FormalChargeWords = FormalCharge.split()
            if len(FormalChargeWords) == FragMolsCount:
                FormalCharges = [int(float(FormalCharge)) for FormalCharge in FormalChargeWords]
            else:
                PrintWarning(
                    "rdkit_utils.GetPsi4XYZFormatString: Ignoring specified value, %s, for FormalCharge molecule property. The number of space delimted specified values, %s,  must match number of fragments, %s, in the molecule..." % (
                    FormalCharge, len(FormalChargeWords), FragMolsCount))
        else:
            FormalCharges = [CalculateFormalCharge(FragMol) for FragMol in FragMols]
    else:
        FormalChargeWords = FormalCharge.split()
        if len(FormalChargeWords) != FragMolsCount:
            PrintWarning(
                "rdkit_utils.GetPsi4XYZFormatString: Ignoring specified value, %s, for FormalCharge paramater. The number of space delimted specified values, %s,  must match number of fragments, %s, in the molecule..." % (
                FormalCharge, len(FormalChargeWords), FragMolsCount))
        else:
            FormalCharges = [int(FormalCharge) for FormalCharge in FormalChargeWords]

    return FormalCharges


def GetSpinMultiplicity(Mol, CheckMolProp=True):
    Name = 'SpinMultiplicity'
    if (CheckMolProp and Mol.HasProp(Name)):
        SpinMultiplicity = Mol.GetProp(Name)
        Values = SpinMultiplicity.split()
        if len(Values) > 1:
            PrintWarning(
                "rdkit_utils.GetSpinMultiplicity: Molecule property, %s, contains multiple values, %s. Calculating spin multiplicity corresponding to total number of free radical electrons for each specified value..." % (
                Name, SpinMultiplicity))
            NumRadicalElectrons = 0
            for Value in Values:
                NumRadicalElectrons += int(float(Value)) - 1

            TotalElectronicSpin = NumRadicalElectrons / 2
            SpinMultiplicity = 2 * TotalElectronicSpin + 1
        else:
            SpinMultiplicity = int(float(SpinMultiplicity))
    else:
        SpinMultiplicity = CalculateSpinMultiplicity(Mol)

    return int(SpinMultiplicity)


def CalculateSpinMultiplicity(Mol):
    """Calculate spin multiplicity of a molecule. The spin multiplicity is calculated
    from the number of free radical electrons using Hund's rule of maximum
    multiplicity defined as 2S + 1 where S is the total electron spin. The
    total spin is 1/2 the number of free radical electrons in a molecule.

    Arguments:
        Mol (object): RDKit molecule object.

    Returns:
        int : Spin multiplicity.

    """

    # Calculate spin multiplicity using Hund's rule of maximum multiplicity...
    NumRadicalElectrons = 0
    for Atom in Mol.GetAtoms():
        NumRadicalElectrons += Atom.GetNumRadicalElectrons()

    TotalElectronicSpin = NumRadicalElectrons / 2
    SpinMultiplicity = 2 * TotalElectronicSpin + 1

    return int(SpinMultiplicity)


def _SetSpinMultiplicitiesForPsi4XYZFormatString(Mol, FragMols, SpinMultiplicity, CheckFragments):
    """Setup spin multiplicites for Psi4 XYZ format string. """

    if not CheckFragments:
        if re.match("^auto$", SpinMultiplicity, re.I):
            MolSpinMultiplicity = GetSpinMultiplicity(Mol)
        else:
            MolSpinMultiplicity = int(SpinMultiplicity)
        return [MolSpinMultiplicity]

    FragMolsCount = len(FragMols)
    SpinMultiplicities = [None] * FragMolsCount

    if re.match("^auto$", SpinMultiplicity, re.I):
        PropName = "SpinMultiplicity"
        if Mol.HasProp(PropName):
            SpinMultiplicity = Mol.GetProp(PropName)
            SpinMultiplicityWords = SpinMultiplicity.split()
            if len(SpinMultiplicityWords) == FragMolsCount:
                SpinMultiplicities = [int(float(SpinMultiplicity)) for SpinMultiplicity in SpinMultiplicityWords]
            else:
                PrintWarning(
                    "rdkit_utils.GetPsi4XYZFormatString: Ignoring specified value, %s, for SpinMultiplicity molecule property. The number of space delimted specified values, %s,  must match number of fragments, %s, in the molecule..." % (
                    SpinMultiplicity, len(SpinMultiplicityWords), FragMolsCount))
        else:
            SpinMultiplicities = [CalculateSpinMultiplicity(FragMol) for FragMol in FragMols]
    else:
        SpinMultiplicityWords = SpinMultiplicity.split()
        if len(SpinMultiplicityWords) != FragMolsCount:
            PrintWarning(
                "rdkit_utils.GetPsi4XYZFormatString: Ignoring specified value, %s, for SpinMultiplicity paramater. The number of space delimted specified values, %s,  must match number of fragments, %s, in the molecule..." % (
                SpinMultiplicity, len(SpinMultiplicityWords), FragMolsCount))
        else:
            SpinMultiplicities = [int(SpinMultiplicity) for SpinMultiplicity in SpinMultiplicityWords]

    return SpinMultiplicities


def GetAtomSymbols(Mol):
    return [Atom.GetSymbol() for Atom in Mol.GetAtoms()]


def GetAtomPositions(Mol, ConfID=-1):
    return Mol.GetConformer(id=ConfID).GetPositions().tolist()


def GetPsi4XYZFormatString(Mol, ConfID=-1, FormalCharge="auto", SpinMultiplicity="auto", Symmetry="auto", NoCom=False,
                           NoReorient=False, CheckFragments=False):
    # Check for fragments...
    Mols = [Mol]
    if CheckFragments:
        Fragments = list(Chem.rdmolops.GetMolFrags(Mol, asMols=True))
        if len(Fragments) > 1:
            Mols = Fragments

    FragMolFormalCharges = _SetFormalChargesForPsi4XYZFormatString(Mol, Mols, FormalCharge, CheckFragments)
    FragMolSpinMultiplicities = _SetSpinMultiplicitiesForPsi4XYZFormatString(Mol, Mols, SpinMultiplicity,
                                                                             CheckFragments)

    # Setup geometry string for Ps4...
    GeometryList = []
    FragMolCount = 0

    for FragMolIndex, FragMol in enumerate(Mols):
        FragMolCount += 1
        if FragMolCount > 1:
            GeometryList.append("--")

        FragMolFormalCharge = FragMolFormalCharges[FragMolIndex]
        FragMolSpinMultiplicity = FragMolSpinMultiplicities[FragMolIndex]
        if FragMolFormalCharge is None or FragMolSpinMultiplicity is None:
            PrintInfo("")
            PrintWarning(
                "rdkit_utils.GetPsi4XYZFormatString: Failed to set formal charge and spin multiplicity values. Both formal charge, %s, and spin multiplicity, %s, must be valid values. These values are either specified explicitly or automatically calculated..." % (
                FragMolFormalCharge, FragMolSpinMultiplicity))
        else:
            GeometryList.append("%s %s" % (FragMolFormalCharge, FragMolSpinMultiplicity))

        AtomSymbols = GetAtomSymbols(FragMol)
        AtomPositions = GetAtomPositions(FragMol, ConfID)

        for AtomSymbol, AtomPosition in zip(AtomSymbols, AtomPositions):
            GeometryList.append("%s %s %s %s" % (AtomSymbol, AtomPosition[0], AtomPosition[1], AtomPosition[2]))

    GeometryList.append("units angstrom")

    if not re.match("^auto$", Symmetry, re.I):
        Name = 'Symmetry'
        if (Mol.HasProp(Name)):
            Symmetry = Mol.GetProp(Name)
        GeometryList.append("symmetry %s" % Symmetry)

    if NoCom:
        GeometryList.append("no_com")

    if NoReorient:
        GeometryList.append("no_reorient")

    Geometry = "\n".join(GeometryList)

    return Geometry
