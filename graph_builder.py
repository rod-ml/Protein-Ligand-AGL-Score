import os
import numpy as np
import pandas as pd
from data_parser import parse_pdb_complex, load_pdbbind_index



def build_subgraph_matrices(complex_data, ligand_element, protein_element, eta=2.0): 
    ligand_atoms = [atom for atom in complex_data['ligand_atoms'] if atom['symbol'] == ligand_element]
    protein_atoms = [atom for atom in complex_data['protein_atoms'] if atom['symbol'] == protein_element] 

    if not ligand_atoms or not protein_atoms:
        return None, None

    num_ligand_atoms = len(ligand_atoms)
    num_protein_atoms = len(protein_atoms)
    distance_matrix = np.zeros((num_ligand_atoms, num_protein_atoms))

    for i in range(num_ligand_atoms):
        coords1 = np.array(ligand_atoms[i]['coords'])
        for j in range(num_protein_atoms):
            coords2 = np.array(protein_atoms[j]['coords'])
            distance = np.linalg.norm(coords1 - coords2)

            if distance <= 12.0:
               distance_matrix[i, j] = distance
            
    weight_matrix = np.exp(-(distance_matrix**2) / (2 * eta ** 2))

    total_atoms = num_ligand_atoms + num_protein_atoms 
    adjacency_matrix = np.zeros((total_atoms, total_atoms))
    
    adjacency_matrix[:num_ligand_atoms, num_ligand_atoms:] = weight_matrix
    adjacency_matrix[num_ligand_atoms:, :num_ligand_atoms] = weight_matrix.T

    laplacian_matrix = -adjacency_matrix
    np.fill_diagonal(laplacian_matrix, np.sum(adjacency_matrix, axis=1))
    return adjacency_matrix, laplacian_matrix


if __name__ == "__main__":
    data_file = "master_complex_data.parquet"

    if os.path.exists(data_file):
        print("Loading master DataFrame from file...")
        master_df = pd.read_parquet(data_file)
    else:
        print("processed data file not found. Please run the data_parser.py script first.")
        master_df = None
    if master_df is not None:
        print("DataFrame loaded successfully!")
        print(master_df.head())

    first_complex = master_df.iloc[0].to_dict()
    adjacency, laplacian = build_subgraph_matrices(first_complex, 'C', 'O')

    if adjacency is not None:
        print("Successfully built Adjacency and Laplacian matrices!")
        print(f"Shape of the Adjacency matrix: {adjacency.shape}")
        print(f"Shape of the Laplacian matrix: {laplacian.shape}")