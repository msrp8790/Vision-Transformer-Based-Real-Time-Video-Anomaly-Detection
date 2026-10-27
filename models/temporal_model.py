import torch
import torch.nn as nn


class TemporalAnomalyModel(nn.Module):
    """
    GRU-based temporal model for video anomaly detection.
    """

    def __init__(
        self,
        input_size=768,
        hidden_size=128,
        num_layers=1,
        num_classes=2,
        dropout=0.2,
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):

        gru_output, hidden_state = self.gru(x)

        # Take the final time step
        final_output = gru_output[:, -1, :]

        output = self.classifier(final_output)

        return output