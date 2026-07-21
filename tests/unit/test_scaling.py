import torch

from realignn.data.scaling import StandardScaler


def test_scaling_round_trip_and_constant_column():
    values = torch.tensor([[1.0, 4.0], [3.0, 4.0]])
    scaler = StandardScaler(2).fit(values)
    transformed = scaler.transform(values)
    assert torch.allclose(transformed.mean(0), torch.zeros(2))
    assert torch.allclose(scaler.inverse_transform(transformed), values)
    assert torch.all(scaler.scale > 0)


def test_unfitted_scaler_fails_loudly():
    scaler = StandardScaler(1)
    try:
        scaler(torch.ones(2, 1))
    except RuntimeError as error:
        assert "not been fitted" in str(error)
    else:
        raise AssertionError("unfitted scaler did not fail")
