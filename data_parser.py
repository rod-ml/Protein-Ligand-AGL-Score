import os
import pandas as pd
from rdkit import Chem
import numpy as np
from Bio.PDB import PDBParser
import pyarrow

import warnings
from Bio.PDB.PDBExceptions import PDBConstructionWarning

warnings.simplefilter('ignore', PDBConstructionWarning)

failed_count = 0

def parse_pdb_complex(pdb_id, data_path, index_data):
    """
    This function will parse through a given PDB and get each
    atom Symbol and position. It will store this data along 
    with PKD score in a dict and return it.
    """

    try:
        pkd_score = index_data.loc[pdb_id]["pkd"]   # grab pkd score
    except KeyError:
        print(f"PDB ID {pdb_id} not found in index.")
        return None
    
    ligand_file_path = os.path.join(data_path, pdb_id, f"{pdb_id}_ligand.sdf")     # file path for the specific ligand file
    protein_file_path = os.path.join(data_path, pdb_id, f"{pdb_id}_protein.pdb")
    
    # check if the ligand and protein file paths exists
    if not os.path.exists(ligand_file_path):
        print(f"Ligand file not found for {pdb_id}")
        return None
    
    if not os.path.exists(protein_file_path):
        print(f"Protein file not found for {pdb_id}")

    parser = PDBParser()
    protein_structure = parser.get_structure("protein", protein_file_path)
    if protein_structure is None:
        print(f"BioPython failed to parse protein for {pdb_id}.")

    protein_atoms = []

    for atom in protein_structure.get_atoms():
        protein_atoms.append({
            'symbol': atom.element,
            'coords': atom.coord.tolist()
        })

    ligand = next(Chem.SDMolSupplier(ligand_file_path, removeHs=False))
    
    if ligand is None:
        print(f"RDKit failed to parse ligand for {pdb_id}.")
        return None

    ligand_atoms = []
    conformer = ligand.GetConformer()
    for atom in ligand.GetAtoms():
        atom_index = atom.GetIdx()
        atom_symbol = atom.GetSymbol()
        atom_position = conformer.GetAtomPosition(atom_index)
        coords = (atom_position.x, atom_position.y, atom_position.z)
        ligand_atoms.append({"symbol": atom_symbol, "coords": coords})
        
    result = {
        "pdb_id": pdb_id,
        "pkd": pkd_score,
        "protein_atoms": protein_atoms,
        "ligand_atoms": ligand_atoms
    }

    return result

def load_pdbbind_index(index_file_path):
    """
    This function will parse the pdb_id and pkd score from the 
    index file in the dataset and put them in a dataframe.
    """
    index_df = pd.read_csv(
        index_file_path,
        sep=r'\s+',
        header=None,
        skiprows=5,
        usecols=[0, 3],     # the pdb_id and pkd scores are in columns 0 and 3
        names=["pdb_id", "pkd"]
    )

    index_df = index_df.set_index('pdb_id')     # set the pdb_id as the index of the datafram

    return index_df

if __name__ == "__main__":
    data_path = "v2007"
    index_path = "v2007/INDEX.2007.refined.data"
    index_data = load_pdbbind_index(index_path)

    pdb_ids = index_data.index.tolist()
    all_complex_data = []

    for pdb_id in pdb_ids:
        print(f"Processing {pdb_id}...")
        
        complex_data = parse_pdb_complex(pdb_id, data_path, index_data)

        if complex_data is not None:
            all_complex_data.append(complex_data)
        else:
            print(f"No data found for {pdb_id}")
            failed_count += 1
        
    print(f"\nSuccesfully processed {len(all_complex_data)}. Failure count = {failed_count}")

    master_complex_df = pd.DataFrame(all_complex_data)
    master_complex_df.to_parquet('master_complex_data.parquet')

    print("Master DataFrame has been saved.")