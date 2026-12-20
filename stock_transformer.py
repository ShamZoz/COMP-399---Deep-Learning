import torch 
import torch.nn as nn 

# Stock Transformer Model
class StockTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        # Step 1: Input projection
        # Convert 12 stock features into 64 dimensions
        self.input_projection = nn.Linear(12, 64)

        # Step 2: Positional embeddings
        # Represent the positions of 30 trading days
        self.position_embedding = nn.Embedding(30, 64)

        # Step 3: Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=1
        )

        # Step 4: Classification head
        # Convert 64 dimensions into one prediction score
        self.classifier = nn.Linear(64, 1)

    def forward(self, x):
        # Step 1: Input projection
        x = self.input_projection(x)

        # Step 2: Add positional embeddings
        positions = torch.arange(30, device=x.device)
        position_vectors = self.position_embedding(positions)
        x = x + position_vectors

        # Step 3: Transformer encoder
        x = self.transformer_encoder(x)

        # Step 4: Select the final trading day
        x = x[:, -1, :]

        # Step 5: Classification head
        x = self.classifier(x)

        return x


# Test our Transformer model
if __name__ == "__main__":
    model = StockTransformer()

    # Put model in evaluation mode for testing
    model.eval()

    # Create sample stock data
    #  30 trading days, 12 features
    test_input = torch.randn(1, 30, 12)

    # Run sample data through the model
    with torch.no_grad():
        test_output = model(test_input)

        # Convert prediction score into probability
        probability = torch.sigmoid(test_output)

    print("Input shape:", test_input.shape)
    print("Model output shape:", test_output.shape)
    print("Predicted probability:", probability.item())
