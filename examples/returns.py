import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from survival_ode.train import train
from survival_ode.network_building_utils import make_hazard_rate_network
from survival_ode.models import SurvivalLogLikelihood
from torch import optim
import torch


def read_dataset(csv_path, waiting_times_column, censorship_flags_column, test_size=0.1):
    def to_torch(array):
        return torch.from_numpy(array).float()

    dataframe = pd.read_csv(csv_path)
    covariate_columns = [
        column
        for column in dataframe.columns
        if column not in {waiting_times_column, censorship_flags_column}
    ]
    train, test = train_test_split(np.arange(dataframe.shape[0]))
    return (
        (
            to_torch(dataframe.loc[train, covariate_columns]),
            to_torch(dataframe.loc[train, waiting_times_column]),
            to_torch(dataframe.loc[train, censorship_flags_column]),
        ),
        (
            to_torch(dataframe.loc[test, covariate_columns]),
            to_torch(dataframe.loc[test, waiting_times_column]),
            to_torch(dataframe.loc[test, censorship_flags_column]),
        ),
    )


def create_epoch_iterator(covariates, waiting_times, censorship_flags, n_epochs, batch_size):
    n_examples = covariates.shape[0]

    def batch_iterator():
        limits = np.arange(0, n_examples, batch_size)
        for batch, idx in enumerate(np.split(np.arange(0, n_examples), limits[1:])):
            yield batch, (covariates[idx], waiting_times[idx], censorship_flags[idx])

    def epoch_iterator():
        for epoch in range(n_epochs):
            yield epoch, batch_iterator()

    return epoch_iterator()


def batch_reporter(epoch_nb, batch_nb, log_likelihood, test_data):
    covariates, waiting_times, censorship_flags = test_data
    current_test_likelihood = log_likelihood(covariates, waiting_times, censorship_flags)
    print(f"END OF BATCH [{epoch_nb:04d}:{batch_nb:04d}]: {current_test_likelihood:5.3f}")


def epoch_reporter(epoch_nb, log_likelihood, test_data):
    covariates, waiting_times, censorship_flags = test_data
    current_test_likelihood = log_likelihood(covariates, waiting_times, censorship_flags)
    print(f"END OF EPOCH [{epoch_nb:04d}]: {current_test_likelihood:5.3f}")


def test_run(
    csv_path,
    waiting_times_column,
    censorship_flags_column,
    covariates_dim=16,
    dim_encoding=16,
    batch_size=256,
    hidden_dim=32,
    num_layers=3,
):
    train_data, test_data = read_dataset(csv_path, waiting_times_column, censorship_flags_column)
    epoch_iterator = create_epoch_iterator(train_data, covariates_dim, batch_size)
    hazard_rate = make_hazard_rate_network(
        covariates_dim,
        dim_encoding,
        covariates_encoder={"hidden_dim": hidden_dim, "num_layers": num_layers},
        time_encoder={"hidden_dim": hidden_dim, "num_layers": num_layers},
        output_block={"hidden_dim": hidden_dim, "num_layers": num_layers},
    )
    log_likelihood = SurvivalLogLikelihood(hazard_rate)
    optimizer = optim.Adam(list(log_likelihood.parameters()))
    train(epoch_iterator, log_likelihood, optimizer, batch_reporter, epoch_reporter, test_data)
