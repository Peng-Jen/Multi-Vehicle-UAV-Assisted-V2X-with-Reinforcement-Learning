class SimpleLogger:
    def __init__(self):
        # Stores per-episode (or per-step) logged statistics
        self.history = []

    def log(self, **kwargs):
        # Append a dictionary of metrics (e.g., reward, loss, latency)
        self.history.append(kwargs)

    def get(self):
        # Return the full logging history
        return self.history
