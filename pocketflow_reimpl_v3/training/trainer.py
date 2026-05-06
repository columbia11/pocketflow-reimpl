class Trainer:
    def __init__(self, model, optimizer=None):
        self.model = model
        self.optimizer = optimizer

    def fit(self, *args, **kwargs):
        raise NotImplementedError('v3 keeps a training scaffold only; dataset/trajectory training is the next step.')
