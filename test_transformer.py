import torch
from stock_transformer import StockTransformer

# Create the same Transformer architecture
model = StockTransformer()

# Load the saved model weights
model.load_state_dict(
    torch.load(
        "best_stock_transformer.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Transformer loaded successfully!")
