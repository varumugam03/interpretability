import torch
import torch.nn as nn
import math

class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 3):
        super().__init__()
        # Learnable positional embeddings since sequence length is small and fixed
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        # Create position IDs: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(x.size(0), -1)
        return x + self.pos_emb(positions)

class ModularArithmeticTransformer(nn.Module):
    def __init__(
        self, 
        modulo: int = 10,
        d_model: int = 128, 
        nhead: int = 4, 
        num_layers: int = 3, 
        dim_feedforward: int = 512, 
        dropout: float = 0.1,
        max_seq_len: int = 3
    ):
        """
        A simple Transformer model for Modular Arithmetic.
        
        Args:
            modulo: The modulo arithmetic base (range of numbers 0 to modulo-1).
            d_model: Embedding and transformer hidden dimension size.
            nhead: Number of attention heads in the transformer layers.
            num_layers: Number of transformer encoder layers.
            dim_feedforward: Size of the feedforward network model in the transformer layer.
            dropout: Dropout probability.
            max_seq_len: Maximum sequence length (for positional embeddings), usually 3 [a, b, EQUALS].
        """
        super().__init__()
        
        self.modulo = modulo
        # Vocabulary size is modulo (for numbers 0 to modulo-1) + 1 (for the '=' token)
        self.vocab_size = modulo + 1 
        self.d_model = d_model
        
        # Embedding layer for tokens
        self.embedding = nn.Embedding(self.vocab_size, d_model)
        self.pos_encoder = LearnablePositionalEncoding(d_model, max_seq_len=max_seq_len)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True,  # Input shape will be (batch_size, seq_len, d_model)
            norm_first=True    # Pre-LN is typically better for stability in training
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers,
            enable_nested_tensor=False # Silences PyTorch UserWarning with norm_first=True
        )
        
        # Final linear layer to project last hidden state to logits
        # We only predict the answer, which must be a number from 0 to modulo - 1.
        # Therefore, output dimension is `modulo`.
        self.linear_out = nn.Linear(d_model, modulo)
        
        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Standard initialization
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.linear_out.bias.data.zero_()
        self.linear_out.weight.data.uniform_(-initrange, initrange)

    def forward(self, x: torch.Tensor, debug: bool = False) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len) containing input tokens.
               E.g., sequences of [a, b, EQUALS_TOKEN].
            debug: If True, prints the shape of the tensor at each intermediate step.
               
        Returns:
            logits: Tensor of shape (batch_size, modulo) containing unnormalized predictions
                    for the answer.
        """
        if debug: print(f"Input shape: {x.shape} (batch_size, seq_len)")

        # 1. Embed tokens and scale, then add positional encodings
        embedded = self.embedding(x) * math.sqrt(self.d_model)
        if debug: print(f"After embedding: {embedded.shape}")
        
        embedded = self.pos_encoder(embedded)
        if debug: print(f"After positional encoding: {embedded.shape}")
        
        # 2. Pass through transformer encoder
        # No causal mask is used, as we allow the model to look at the full equation
        # [a, b, =] bidirectional attention
        hidden_states = self.transformer_encoder(embedded)
        if debug: print(f"After transformer encoder: {hidden_states.shape}")
        
        # 3. Take the hidden state corresponding to the last sequence token (the '=' token)
        # We will use this token to predict the answer.
        # hidden_states shape: (batch_size, seq_len, d_model)
        last_hidden_state = hidden_states[:, -1, :]  # Shape: (batch_size, d_model)
        if debug: print(f"After extracting last token state ([:, -1, :]): {last_hidden_state.shape}")
        
        # 4. Project to output logits
        logits = self.linear_out(last_hidden_state)  # Shape: (batch_size, modulo)
        if debug: print(f"Final logits shape after linear projection: {logits.shape}")
        
        return logits


if __name__ == "__main__":
    print("Testing ModularArithmeticTransformer setup...")
    
    MODULO = 10
    BATCH_SIZE = 4
    SEQ_LEN = 3 # [a, b, =]
    
    model = ModularArithmeticTransformer(
        modulo=MODULO,
        d_model=128,
        nhead=4,
        num_layers=3,        # 3 layer transformer as requested
        dim_feedforward=512,
        max_seq_len=SEQ_LEN
    )
    
    # Mock inputs (batch of 4 equations)
    # Token 10 is the '=' sign (since modulo=10 means numbers 0-9)
    sample_inputs = torch.tensor([
        [1, 2, 10],
        [9, 9, 10],
        [5, 5, 10],
        [0, 8, 10]
    ])
    
    print(f"Model architecture:\n{model}")
    print("\nTotal trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    
    print("\n--- Tensor Data Flow ---")
    # Forward pass
    logits = model(sample_inputs, debug=True)
    print("------------------------")
    
    print(f"\nForward pass successful! Expected Shape: ({BATCH_SIZE}, {MODULO})")
