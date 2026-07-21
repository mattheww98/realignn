import torch

from realignn.nn.edge_gated_conv import EdgeGatedGraphConv


def test_edge_gated_conv_matches_reference_equation():
    torch.manual_seed(7)
    layer = EdgeGatedGraphConv(3, 3, normalization="none")
    node_features = torch.randn(4, 3)
    edge_index = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]])
    edge_features = torch.randn(5, 3)
    source, destination = edge_index

    messages = (
        layer.src_gate(node_features[source])
        + layer.dst_gate(node_features[destination])
        + layer.edge_gate(edge_features)
    )
    gates = torch.sigmoid(messages)
    numerator = torch.zeros_like(node_features)
    denominator = torch.zeros_like(node_features)
    for edge in range(edge_index.shape[1]):
        target = destination[edge]
        numerator[target] += gates[edge] * layer.dst_update(node_features[source[edge]])
        denominator[target] += gates[edge]
    expected_nodes = node_features + torch.nn.functional.silu(
        layer.src_update(node_features) + numerator / (denominator + 1.0e-6)
    )
    expected_edges = edge_features + torch.nn.functional.silu(messages)

    actual_nodes, actual_edges = layer(node_features, edge_index, edge_features)
    assert torch.allclose(actual_nodes, expected_nodes, atol=1.0e-7)
    assert torch.allclose(actual_edges, expected_edges, atol=1.0e-7)
