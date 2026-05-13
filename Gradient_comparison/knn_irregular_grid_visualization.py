import sys
import os
# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.neighbors import NearestNeighbors

def create_irregular_knn_graph_visualization():
    # 1. Create a 2D domain [0, 1]^2 with a 4x4 grid
    x = np.linspace(0, 1, 4)
    y = np.linspace(0, 1, 4)
    xv, yv = np.meshgrid(x, y)
    
    # 2. Store all the position coordinates of the domain nodes
    coords = np.stack([xv.ravel(), yv.ravel()], axis=-1)
    
    # 3. Make it irregular by adding small random perturbations
    # Using a fixed seed for reproducibility
    np.random.seed(42)
    noise = np.random.uniform(-0.05, 0.05, size=coords.shape)
    coords = coords + noise
    
    # Ensure coordinates stay within [0, 1] (optional, but good for visualization)
    coords = np.clip(coords, 0, 1)
    
    ks = [4, 5, 6]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, k in enumerate(ks):
        # 4. Make a KNN graph (Undirected)
        # n_neighbors=k+1 because the point itself is its own nearest neighbor
        nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='ball_tree').fit(coords)
        distances, indices = nbrs.kneighbors(coords)
        
        G = nx.Graph()
        # Add nodes with positions
        for idx, pos in enumerate(coords):
            G.add_node(idx, pos=pos)
            
        # Add edges based on KNN
        for idx in range(len(coords)):
            # Skip the first index as it is the point itself
            for neighbor_idx in indices[idx][1:]:
                G.add_edge(idx, neighbor_idx)
        
        # 5. Visualize in subplots
        pos = nx.get_node_attributes(G, 'pos')
        nx.draw(G, pos, ax=axes[i], with_labels=True, node_size=500, node_color='lightgreen', font_size=10, font_weight='bold')
        axes[i].set_title(f'KNN Graph (K={k})')
        axes[i].set_aspect('equal')
        axes[i].set_xlim(-0.1, 1.1)
        axes[i].set_ylim(-0.1, 1.1)

    plt.tight_layout(pad=3.0)
    output_path = 'knn_irregular_grid_visualization.png'
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Plot saved to {output_path}")
    plt.show()

if __name__ == "__main__":
    create_irregular_knn_graph_visualization()
