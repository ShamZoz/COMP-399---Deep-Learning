
import torch
import torch.nn as nn

class StockLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        # 12 features, 64 hidden units
        self.lstm = nn.LSTM(
            input_size=12,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        # Predict up or down
        self.classifier = nn.Linear(64, 1)

    def forward(self, x):
        # Process the 30-day sequence
        output, (hidden, cell) = self.lstm(x)

        # Use the final hidden state
        last_hidden = hidden[-1]

        # Return one prediction per stock sequence
        return self.classifier(last_hidden)


if __name__ == "__main__":
    model = StockLSTM()

    test_input = torch.randn(64, 30, 12)
    test_output = model(test_input)

    print("LSTM Input Shape:", test_input.shape)
    print("LSTM Output Shape:", test_output.shape)
