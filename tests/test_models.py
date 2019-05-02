import pytest
import torch
import torch.nn as nn
from survival_ode.models import HazardRate, LHSTotalHazardODE, TotalHazard, SurvivalLogLikelihood


DIM_FEATURES = 128
DIM_HIDDEN = 64
BATCH_SIZE = 512
NUM_TIME_INTERVALS = 256
MIN_TIME = 0
MAX_TIME = 25


class Lambda(nn.Module):
    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


@pytest.fixture
def covariates_encoder():
    return nn.Sequential(nn.Linear(DIM_FEATURES, DIM_HIDDEN), nn.SELU())


@pytest.fixture
def time_encoder():
    return nn.Sequential(nn.Linear(1, DIM_HIDDEN), nn.SELU())


@pytest.fixture
def output_block():
    return nn.Sequential(nn.Linear(2 * DIM_HIDDEN, 1), nn.SELU(), Lambda(torch.exp))


@pytest.fixture
def hazard_rate(covariates_encoder, time_encoder, output_block):
    return HazardRate(covariates_encoder, time_encoder, output_block)


@pytest.fixture
def lhs_ode(hazard_rate):
    return LHSTotalHazardODE(hazard_rate)


@pytest.fixture
def total_hazard(hazard_rate):
    return TotalHazard(hazard_rate)


@pytest.fixture
def log_likelihood(hazard_rate):
    return SurvivalLogLikelihood(hazard_rate)


def test_hazard_rate_unidimensional_input(hazard_rate):
    covariates = torch.randn((1, DIM_FEATURES))
    time = torch.tensor(1.0)
    output = hazard_rate(time, covariates)
    assert output.shape == torch.Size([1, 1])
    assert torch.all(output > 0)


def test_hazard_rate_multidimensional_input(hazard_rate):
    covariates = torch.randn((BATCH_SIZE, DIM_FEATURES))
    time = torch.exp(torch.randn(BATCH_SIZE))
    output = hazard_rate(time, covariates)
    assert output.shape == torch.Size([BATCH_SIZE, 1])
    assert torch.all(output > 0)


def test_lhs_ode(lhs_ode):
    covariates = torch.randn((BATCH_SIZE, DIM_FEATURES + 1))
    time = torch.tensor(1.0)
    output = lhs_ode(time, covariates)
    assert output.shape == torch.Size([BATCH_SIZE, DIM_FEATURES + 1])


def test_total_hazard_ode_integration(total_hazard):
    covariates = torch.randn((BATCH_SIZE, DIM_FEATURES))
    times = torch.linspace(0.0, 120.0, NUM_TIME_INTERVALS)
    output = total_hazard.ode_integration(covariates, times)
    assert output.shape == torch.Size([NUM_TIME_INTERVALS, BATCH_SIZE, DIM_FEATURES + 1])
    for t in range(times.shape[0]):
        assert torch.all(output[t, :, 1:] == covariates)
        if t == 0:
            assert torch.all(output[t, :, 0] == 0)
        else:
            assert torch.all(output[t, :, 0] > 0)


def test_get_total_hazard(total_hazard):
    covariates = torch.randn((BATCH_SIZE, DIM_FEATURES))
    times = torch.linspace(0.0, 120.0, NUM_TIME_INTERVALS)
    output = total_hazard.get_total_hazard(covariates, times)
    assert output.shape == torch.Size([NUM_TIME_INTERVALS, BATCH_SIZE])


def test_total_hazard_forward(total_hazard):
    waiting_times = torch.randint(MIN_TIME, MAX_TIME, (BATCH_SIZE,)).float()
    covariates = torch.randn((BATCH_SIZE, DIM_FEATURES))
    output = total_hazard(covariates, waiting_times)
    assert output.shape == torch.Size([BATCH_SIZE])
    assert torch.all(output[waiting_times == 0] == 0.0)


def test_survival_log_likelihood(log_likelihood):
    waiting_times = torch.randint(MIN_TIME, MAX_TIME, (BATCH_SIZE,)).float()
    covariates = torch.randn((BATCH_SIZE, DIM_FEATURES))
    censorship_flag = (torch.randn((BATCH_SIZE,)) > 0.75).float()
    log_lk = log_likelihood(covariates, waiting_times, censorship_flag)
    assert log_lk.shape == torch.Size([])
