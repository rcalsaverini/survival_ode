from numpy import random as rnd
import numpy as np
from survival_ode.train import train
from survival_ode.network_building_utils import make_hazard_rate_network
from survival_ode.models import SurvivalLogLikelihood
from torch import optim
import torch


def create_dataset(n_examples, n_covariates):
    weights = rnd.normal(size=(n_covariates,))
    covariates = rnd.normal(size=(n_examples, n_covariates))
    time_to_event = rnd.lognormal(covariates.dot(weights))
    censorship_flags = rnd.randint(0, 2, size=n_examples)
    waiting_times = (
        rnd.uniform(0, time_to_event) * (1 - censorship_flags) + censorship_flags * time_to_event
    )
    return covariates, waiting_times, censorship_flags


def create_epoch_iterator(train_data, n_epochs, batch_size):
    covariates, waiting_times, censorship_flags = train_data
    n_examples = covariates.shape[0]

    def batch_iterator():
        limits = np.arange(0, n_examples, batch_size)
        batches = np.split(np.arange(0, n_examples), limits[1:])
        for batch, batch_slice in enumerate(batches):
            yield batch, (
                torch.from_numpy(covariates[batch_slice]).float(),
                torch.from_numpy(waiting_times[batch_slice]).float(),
                torch.from_numpy(censorship_flags[batch_slice]).float(),
            )

    def epoch_iterator():
        for epoch in range(n_epochs):
            yield epoch, batch_iterator()

    return epoch_iterator()


def batch_reporter(epoch_nb, batch_nb, log_likelihood, test_data):
    covariates, waiting_times, censorship_flags = test_data
    current_test_likelihood = log_likelihood(
        torch.from_numpy(covariates).float(),
        torch.from_numpy(waiting_times).float(),
        torch.from_numpy(censorship_flags).float(),
    )
    print(f"END OF BATCH [{epoch_nb:04d}:{batch_nb:04d}]: {current_test_likelihood:5.3f}")


def epoch_reporter(epoch_nb, log_likelihood, test_data):
    covariates, waiting_times, censorship_flags = test_data
    current_test_likelihood = log_likelihood(
        torch.from_numpy(covariates).float(),
        torch.from_numpy(waiting_times).float(),
        torch.from_numpy(censorship_flags).float(),
    )
    print(f"END OF EPOCH [{epoch_nb:04d}]: {current_test_likelihood:5.3f}")


def test_run():
    train_size = 2048
    test_size = 256
    covariates_dim = 16
    dim_encoding = 16
    batch_size = 256
    train_data = create_dataset(train_size, covariates_dim)
    test_data = create_dataset(test_size, covariates_dim)
    epoch_iterator = create_epoch_iterator(train_data, covariates_dim, batch_size)
    hazard_rate = make_hazard_rate_network(
        covariates_dim,
        dim_encoding,
        covariates_encoder={"hidden_dim": 32, "num_layers": 3},
        time_encoder={"hidden_dim": 32, "num_layers": 3},
        output_block={"hidden_dim": 32, "num_layers": 3},
    )
    log_likelihood = SurvivalLogLikelihood(hazard_rate)
    optimizer = optim.Adam(list(log_likelihood.parameters()))
    train(epoch_iterator, log_likelihood, optimizer, batch_reporter, epoch_reporter, test_data)


if __name__ == "__main__":
    test_run()
