import numpy as np
import os
import pandas as pd
from graph_builder import build_subgraph_matrices

def extract_eigenvalue_features(matrix):
    """
    calculates the eigenvalues of a given matrix. 
    Returns computed statistics as features.
    """

    if matrix is None:
        return None
    
    eigenvalues = np.linalg.eigvalsh(matrix)
    positive_eigenvalues = eigenvalues[eigenvalues > 0]

    if len(positive_eigenvalues) == 0:
        return None
    
    features = {
        "sum": np.sum(positive_eigenvalues),
        "mean": np.mean(positive_eigenvalues),
        "max": np.max(positive_eigenvalues),
        "min": np.min(positive_eigenvalues),
        "std": np.std(positive_eigenvalues)
    }

    return features

def generate_full_feature_vector(complex_data):
    """
    Generates a complete feature vector for a single complex.
    """

    element_pairs = [
    # Carbon (Protein) Interactions
    ('H', 'C'), ('C', 'C'), ('N', 'C'), ('O', 'C'), ('F', 'C'), 
    ('P', 'C'), ('S', 'C'), ('Cl', 'C'), ('Br', 'C'), ('I', 'C'),
    
    # Nitrogen (Protein) Interactions
    ('H', 'N'), ('C', 'N'), ('N', 'N'), ('O', 'N'), ('F', 'N'),
    ('P', 'N'), ('S', 'N'), ('Cl', 'N'), ('Br', 'N'), ('I', 'N'),

    # Oxygen (Protein) Interactions
    ('H', 'O'), ('C', 'O'), ('N', 'O'), ('O', 'O'), ('F', 'O'),
    ('P', 'O'), ('S', 'O'), ('Cl', 'O'), ('Br', 'O'), ('I', 'O'),

    # Sulfur (Protein) Interactions
    ('H', 'S'), ('C', 'S'), ('N', 'S'), ('O', 'S'), ('F', 'S'),
    ('P', 'S'), ('S', 'S'), ('Cl', 'S'), ('Br', 'S'), ('I', 'S'),
    ]

    full_feature_vector = {}

    for ligand_element, protein_element in element_pairs:
        adjacency_matrix, laplacian_matrix = build_subgraph_matrices(complex_data, ligand_element, protein_element)
        adjacency_features = extract_eigenvalue_features(adjacency_matrix)
        laplacian_features = extract_eigenvalue_features(laplacian_matrix)

        if adjacency_features:
            for key, value in adjacency_features.items():
                feature_name = f"adjacency_{ligand_element}-{protein_element}_{key}"
                full_feature_vector[feature_name] = value
                
        if laplacian_features:
            for key, value in laplacian_features.items():
                feature_name = f"laplacian_{ligand_element}-{protein_element}_{key}"
                full_feature_vector[feature_name] = value
        
    return full_feature_vector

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
        adj, lap = build_subgraph_matrices(first_complex, 'C', 'O')

        if adj is not None:
            adj_features = extract_eigenvalue_features(adj)
            print("\nSuccessfully extracted features from Adjacency matrix!")
            print(adj_features)
        if lap is not None:
            lap_features = extract_eigenvalue_features(lap)
            print("\nSuccessfully extracted features from Laplacian matrix!")
            print(lap_features)

        
        features = generate_full_feature_vector(first_complex)
        if features:
            print("\nSuccessfully generated a full feature vector!")
            for i, (key, value) in enumerate(features.items()):
                if i >= 5:
                    break
                print(f"{key}: {value}")


    