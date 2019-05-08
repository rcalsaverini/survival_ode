import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint as odeint


class HazardRate(nn.Module):
    def __init__(self, covariates_encoder, time_encoder, output_block):
        super().__init__()
        self.covariates_encoder = covariates_encoder
        self.time_encoder = time_encoder
        self.output_block = output_block

    def forward(self, time, x):
        covariates_encoding = self.covariates_encoder(x)
        time_encoding = self.time_encoder(time.reshape(-1, 1))
        joint_encoding = torch.cat((covariates_encoding, time_encoding), 1)
        return self.output_block(joint_encoding)


class LHSTotalHazardODE(nn.Module):
    def __init__(self, hazard_rate):
        super().__init__()
        self.hazard_rate = hazard_rate

    def forward(self, time, hazard_rate_and_covariates):
        n_batches = hazard_rate_and_covariates.shape[0]
        reshaped_time = time.reshape([-1, 1]).expand([n_batches, 1]).clone()
        covariates = hazard_rate_and_covariates[:, 1:]
        diff_covariates = torch.zeros_like(covariates)
        diff_total_hazard = self.hazard_rate(reshaped_time, covariates)
        return torch.cat((diff_total_hazard, diff_covariates), 1)


class TotalHazard(nn.Module):
    def __init__(self, hazard_rate, method="rk4", atol=1e-10):
        super().__init__()
        self.method = method
        self.atol = atol
        self.ode_lhs = LHSTotalHazardODE(hazard_rate)

    def ode_integration(self, covariates, output_times):
        n_batches = covariates.shape[0]
        total_hazard_init = torch.zeros((n_batches, 1))
        init_values = torch.cat((total_hazard_init, covariates), 1)
        return odeint(self.ode_lhs, init_values, output_times, method=self.method, atol=self.atol)

    def get_total_hazard(self, covariates, output_times):
        integrated_output = self.ode_integration(covariates, output_times)
        total_hazard = integrated_output[:, :, 0]
        return total_hazard

    def forward(self, covariates, waiting_times):
        n_batches = covariates.shape[0]
        unique_times, unique_index = torch.unique(waiting_times, return_inverse=True, sorted=True)
        total_hazard = self.get_total_hazard(covariates, unique_times)
        return total_hazard[unique_index, range(n_batches)]


class SurvivalLogLikelihood(nn.Module):
    def __init__(self, hazard_rate):
        super(SurvivalLogLikelihood, self).__init__()
        self.hazard_rate = hazard_rate
        self.total_hazard = TotalHazard(hazard_rate)

    def forward(self, covariates, waiting_times, censorship_flag):
        hazard_rate = self.hazard_rate(waiting_times, covariates)
        total_hazard = self.total_hazard(covariates, waiting_times)
        return (-total_hazard + (1 - censorship_flag) * torch.log(hazard_rate)).mean()
