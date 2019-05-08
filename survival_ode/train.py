def train(epoch_iterator, log_likelihood, optimizer, batch_reporter, epoch_reporter, test_data):
    for epoch_nb, batch_iterator in epoch_iterator:
        for batch_nb, (covariates, waiting_times, censorship_flags) in batch_iterator:
            optimizer.zero_grad()
            current_loss = -log_likelihood(covariates, waiting_times, censorship_flags)
            current_loss.backward()
            optimizer.step()
            batch_reporter(epoch_nb, batch_nb, log_likelihood, test_data)
        epoch_reporter(epoch_nb, log_likelihood, test_data)
