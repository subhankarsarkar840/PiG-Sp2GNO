import torch
import networkx as nx
import matplotlib.pyplot as plt
import os
import numpy as np


def plot_graph(pos, edge_index, index):
    # Create a NetworkX graph from edge_index
    os.makedirs('plots', exist_ok = True)
    G = nx.Graph()
    edge_list = edge_index.T.tolist()
    G.add_edges_from(edge_list)

    # Plot the graph
    plt.figure(figsize=(8, 8))
    nx.draw(G, pos.numpy(), with_labels=True, node_size=300, node_color='skyblue', font_size=10, font_color='black')
    plt.title('Graph Plot')
    plt.savefig(f'plots/graph_plot_{index}.png')
    plt.close()

    # Get connected components
    components = list(nx.connected_components(G))

    # Plot nodes of different connected components
    plt.figure(figsize=(8, 8))
    colors = ['r', 'g', 'b', 'y', 'c', 'm']  # You can extend this list as needed
    for i, component in enumerate(components):
        component_pos = pos[list(component)].numpy()
        plt.scatter(component_pos[:, 0], component_pos[:, 1], color=colors[i % len(colors)], label=f"Component {i}")

    plt.title('Nodes of Different Connected Components')
    plt.legend()
    plt.savefig(f'plots/connected_components_{index}.png')
    plt.close()

    # Calculate the degree matrix
    degrees = torch.zeros(pos.size(0))
    for node in G.nodes():
        degrees[node] = G.degree[node]
    degree_matrix = torch.diag(degrees)

    # Print diagonal elements of the degree matrix
    print("Diagonal Elements of Degree Matrix:")
    print(torch.diag(degree_matrix))
    print('max degree', torch.max(torch.diag(degree_matrix)))
    print('min degree', torch.min(torch.diag(degree_matrix)))
    print('mean degree', torch.mean(torch.diag(degree_matrix)))
    print('edge_index.shape', edge_index.shape)

    # Plot histogram of degree distribution
    plt.figure(figsize=(8, 6))
    plt.hist(degrees.numpy(), bins=20, color='skyblue', edgecolor='black')
    plt.title('Degree Distribution')
    plt.xlabel('Degree')
    plt.ylabel('Frequency')
    plt.savefig(f'plots/degree_distribution_{index}.png')
    plt.close()

    return degree_matrix



def plot_graph_1d(pos, edge_index, index):
    """
    Plots a 1D graph and its properties from a 1D position tensor and edge index.

    Args:
        pos (torch.Tensor): A 1D tensor of shape [N,] representing the position of N nodes.
                            It's assumed to be on the CPU.
        edge_index (torch.Tensor or compatible list): A tensor of shape [2, E] or a list
                                                     representing E edges.
        index (int or str): An index used for naming the saved plot files.

    Returns:
        torch.Tensor: The degree matrix of the graph.
    """

    # Validate input position tensor
    if not torch.is_tensor(pos):
        raise TypeError("Position 'pos' must be a PyTorch tensor.")
    if pos.ndim != 1:
        raise ValueError(f"Position tensor 'pos' must be 1D (shape [N,]), but got {pos.ndim}D (shape {pos.shape})")
    
    # Ensure pos is on CPU for numpy conversion later
    pos = pos.cpu()

    num_nodes = pos.size(0)

    # Create 'plots' directory if it doesn't exist
    os.makedirs('plots', exist_ok=True)

    # Create a NetworkX graph
    G = nx.Graph()
    if num_nodes > 0:
        G.add_nodes_from(range(num_nodes)) # Add all nodes, including isolated ones

    # Process edge_index
    if torch.is_tensor(edge_index) and edge_index.numel() > 0:
        current_edge_index = edge_index.cpu() # Ensure CPU
        if current_edge_index.dtype != torch.long:
            current_edge_index = current_edge_index.long()
        edge_list = current_edge_index.T.tolist()
        G.add_edges_from(edge_list)
    elif not torch.is_tensor(edge_index) and edge_index is not None and len(edge_index) > 0 :
        try:
            # Attempt to convert list-like edge_index to tensor
            temp_edge_index = torch.tensor(edge_index, dtype=torch.long).cpu()
            edge_list = temp_edge_index.T.tolist()
            G.add_edges_from(edge_list)
        except Exception as e:
            print(f"Warning: Could not process edge_index. Expected PyTorch tensor or compatible list. Error: {e}")
    # If edge_index is empty or None, G will have nodes but no edges initially.

    ## 1. Plot the graph 📈
    # Nodes are laid out on the x-axis based on their 1D positions.
    plt.figure(figsize=(12, 3)) # Adjusted for a typically wider 1D layout
    
    nx_plot_positions = {}
    if num_nodes > 0:
        for i in range(num_nodes):
            nx_plot_positions[i] = (pos[i].item(), 0) # (x_position, y_position=0)

    if num_nodes > 0:
        nx.draw(G, nx_plot_positions, with_labels=True, node_size=300, node_color='skyblue', 
                font_size=10, font_color='black')
        plt.yticks([]) # No meaningful y-axis for this primary graph plot
        plt.xlabel("Position (from 1D tensor)")
    else:
        plt.text(0.5, 0.5, "No nodes to plot", ha='center', va='center') # Handle empty graph

    plt.title(f'1D Graph Plot - Index {index}')
    plt.savefig(f'plots/graph_plot_1d_{index}.png')
    plt.close()

    ## 2. Plot nodes of different connected components 🧩
    if num_nodes > 0:
        components = list(nx.connected_components(G))
    else:
        components = []

    # Adjust height based on number of components for clarity
    fig_height = max(4, len(components) * 0.6) if components else 4
    plt.figure(figsize=(12, fig_height))
    
    # A list of distinct colors for components
    component_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

    if not components:
        if num_nodes > 0: # Nodes exist but no edges, or single component
             if num_nodes == 1 and not G.edges(): # Single isolated node
                 plt.scatter([pos[0].item()], [0], color=component_colors[0], label="Component 0", s=50)
             elif G.number_of_nodes() > 0 : # Handles case where all nodes are in one component implicitly
                 pass # Will be handled by degree plot, or could plot all nodes here if desired
        else: # No nodes at all
            plt.text(0.5, 0.5, "No components to plot", ha='center', va='center')

    y_tick_positions = []
    y_tick_labels = []
    for i, component_nodes in enumerate(components):
        nodes_in_component = list(component_nodes)
        if not nodes_in_component:
            continue

        # Get 1D positions for nodes in the current component
        component_x_coords = pos[nodes_in_component].numpy()
        
        # Assign a distinct y-level for each component to visualize them separately
        y_level = i * 0.4 # Adjust spacing as needed
        component_y_coords = np.full_like(component_x_coords, y_level, dtype=float)

        plt.scatter(component_x_coords, component_y_coords, 
                    color=component_colors[i % len(component_colors)], 
                    label=f"Component {i}", s=60, alpha=0.9)
        y_tick_positions.append(y_level)
        y_tick_labels.append(f"C{i}")
    
    if y_tick_positions: # If there were any components plotted
        plt.yticks(y_tick_positions, y_tick_labels)
        plt.xlabel("Position (from 1D tensor)")
        plt.ylabel("Component Group")
        plt.legend(title="Components", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout(rect=[0, 0, 0.88, 1]) # Adjust layout to make space for legend
    elif num_nodes > 0 and not components: # All nodes isolated (if G has nodes but no edges)
        # Plot all nodes on a single line if no explicit components > 1 (e.g. all isolated)
        all_x_coords = pos.numpy()
        all_y_coords = np.zeros_like(all_x_coords)
        plt.scatter(all_x_coords, all_y_coords, color=component_colors[0], label="Nodes (single component or all isolated)", s=50)
        plt.yticks([0],["Nodes"])
        plt.xlabel("Position (from 1D tensor)")
        plt.ylabel("")
        plt.legend(title="Nodes", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout(rect=[0, 0, 0.88, 1])


    plt.title(f'Nodes of Different Connected Components (1D) - Index {index}')
    plt.savefig(f'plots/connected_components_1d_{index}.png')
    plt.close()

    ## 3. Calculate the degree matrix and related statistics 📊
    print(f"\n--- Degree Statistics for Graph {index} ---")
    if num_nodes > 0:
        degrees_list = [G.degree(i) for i in range(num_nodes)] # G.degree[i] if G has all nodes 0..N-1
        degrees = torch.tensor(degrees_list, dtype=torch.long)
        
        # The degree_matrix is a diagonal matrix with degrees on the diagonal
        # For most practical purposes, the 'degrees' tensor itself is more useful than the full matrix
        degree_matrix_sparse = torch.diag(degrees.float()) # Use .float() for torch.diag if needed by other ops

        print("Node Degrees:")
        print(degrees)
        print(f'Max degree: {torch.max(degrees).item() if degrees.numel() > 0 else "N/A"}')
        print(f'Min degree: {torch.min(degrees).item() if degrees.numel() > 0 else "N/A"}')
        print(f'Mean degree: {torch.mean(degrees.float()).item() if degrees.numel() > 0 else "N/A"}')
    else:
        print("No nodes in the graph to calculate degrees.")
        degrees = torch.empty(0, dtype=torch.long)
        degree_matrix_sparse = torch.empty(0, 0, dtype=torch.float) # Empty degree matrix

    print(f'edge_index shape: {edge_index.shape if torch.is_tensor(edge_index) else "N/A (edge_index not a tensor or is None)"}')

    ## 4. Plot histogram of degree distribution  distribución
    plt.figure(figsize=(8, 6))
    if num_nodes > 0 and degrees.numel() > 0:
        max_degree = torch.max(degrees).item()
        # Create bins appropriate for integer degrees, from 0 to max_degree
        # Bin edges are set like [-0.5, 0.5, 1.5, ..., max_degree + 0.5]
        # This centers integer degrees within the bars.
        bins_for_hist = np.arange(-0.5, max_degree + 1.5, 1) if max_degree >=0 else np.array([-0.5,0.5])
        
        plt.hist(degrees.numpy(), bins=bins_for_hist, color='skyblue', edgecolor='black', rwidth=0.8)
        plt.xticks(np.arange(0, max_degree + 1, 1)) # Ensure x-ticks are integers for degrees
    else:
        plt.text(0.5, 0.5, "No degree data to plot", ha='center', va='center')
        
    plt.title(f'Degree Distribution - Index {index}')
    plt.xlabel('Degree')
    plt.ylabel('Frequency')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(f'plots/degree_distribution_1d_{index}.png')
    plt.close()

    return degree_matrix_sparse