from .models import SurvivalLogLikelihood
from torch import optim


def prepare_rms_prop_training(hazard_rate_network, learning_rate=1e-3):
    log_likelihood = SurvivalLogLikelihood(hazard_rate_network)
    parameters = list(log_likelihood.parameters())
    optimizer = optim.RMSprop(parameters, lr=learning_rate)
    return log_likelihood, optimizer


def train(epoch_iterator, preparator, batch_reporter, epoch_reporter, test_data):
    log_likelihood, optimizer = preparator()
    for epoch_nb, batch_iterator in epoch_iterator:
        for batch_nb, (covariates, waiting_times, censorship_flags) in batch_iterator:
            optimizer.zero_grad()
            current_loss = -log_likelihood(covariates, waiting_times, censorship_flags)
            current_loss.backwards()
            optimizer.step()
            batch_reporter(epoch_nb, batch_nb, covariates, waiting_times, censorship_flags, test_data)
        epoch_reporter(epoch_nb, test_data)
