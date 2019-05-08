from survival_ode.network_building_utils import make_cell, make_block

import pytest
import torch
from hypothesis import given
from hypothesis.strategies import integers


@given(input_dim=integers(1, 64), output_dim=integers(2, 64), batch_size=integers(2, 64))
def test_make_cell_correct_output_shape(input_dim, output_dim, batch_size):
    """Check if output from a cell has the correct dimension/shape."""
    cell = make_cell(input_dim, output_dim)
    cell_input = torch.randn((batch_size, input_dim))
    cell_output = cell(cell_input)
    assert cell_output.shape == torch.Size([batch_size, output_dim])


@given(input_dim=integers(1, 64), output_dim=integers(2, 64))
def test_make_cell_components_when_output_dim_is_gte_2(input_dim, output_dim):
    """Check if output from a cell has the correct dimension/shape."""
    cell = make_cell(input_dim, output_dim)
    linear, selu, batch_norm = tuple(cell.children())
    assert isinstance(linear, torch.nn.Linear)
    assert isinstance(selu, torch.nn.SELU)
    assert isinstance(batch_norm, torch.nn.BatchNorm1d)


@given(input_dim=integers(1, 64))
def test_make_cell_components_when_output_dim_is_1(input_dim):
    output_dim = 1
    cell = make_cell(input_dim, output_dim)
    linear, selu = tuple(cell.children())
    assert isinstance(linear, torch.nn.Linear)
    assert isinstance(selu, torch.nn.SELU)


@given(input_dim=integers(1, 64), output_dim=integers(2, 64), hidden_dim=integers(1, 64))
def test_make_block_fail_with_wrong_num_layers(input_dim, output_dim, hidden_dim):
    num_layers = 1
    with pytest.raises(ValueError):
        make_block(input_dim, output_dim, hidden_dim, num_layers)


@given(
    input_dim=integers(1, 64),
    output_dim=integers(2, 64),
    hidden_dim=integers(1, 64),
    num_layers=integers(2, 64),
    batch_size=integers(2, 64),
)
def test_make_block_output_shape(input_dim, output_dim, hidden_dim, num_layers, batch_size):
    block = make_block(input_dim, output_dim, hidden_dim, num_layers)
    block_input = torch.randn((batch_size, input_dim))
    block_output = block(block_input)
    assert block_output.shape == torch.Size([batch_size, output_dim])


@given(
    input_dim=integers(1, 64),
    output_dim=integers(2, 64),
    hidden_dim=integers(1, 64),
    num_layers=integers(2, 64),
    batch_size=integers(2, 64),
)
def test_make_block(input_dim, output_dim, hidden_dim, num_layers, batch_size):
    block = make_block(input_dim, output_dim, hidden_dim, num_layers)
    block_input = torch.randn((batch_size, input_dim))
    block_output = block(block_input)
    block_children = list(block.children())
    first_layer = block_children[0]
    first_layer_output = first_layer(block_input)
    assert block_output.shape == torch.Size([batch_size, output_dim])
    assert first_layer_output.shape == torch.Size([batch_size, hidden_dim])
    assert len(block_children) == num_layers
