import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse
import os

from dataset import get_dataloaders
from model import ModularArithmeticTransformer
from optim import Muon

def get_optimizers(model, lr_adamw=1e-3, lr_muon=0.02, weight_decay=0.01):
    """
    Separates model parameters into 1D (AdamW) and 2D+ (Muon) optimizers,
    as recommended by the Muon paper. Embedding and last linear layers 
    should also ideally use AdamW.
    """
    adamw_params = []
    muon_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        # The Muon paper recommends standard optimizer (AdamW) for:
        # - Embeddings
        # - Final fully connected layer
        # - 0D or 1D parameters (biases, layernorm weights)
        if param.ndim < 2 or 'embedding' in name or 'linear_out' in name or 'pos_emb' in name:
            adamw_params.append(param)
        else:
            # 2D+ parameters in the transformer layers (QKV matrices, MLPs)
            muon_params.append(param)
            
    print(f"Num params in AdamW: {sum(p.numel() for p in adamw_params)}")
    print(f"Num params in Muon:  {sum(p.numel() for p in muon_params)}")
    
    # We apply weight decay only to >1D tensors in AdamW following standard practices
    adamw_decay_params = [p for p in adamw_params if p.ndim >= 2]
    adamw_nodecay_params = [p for p in adamw_params if p.ndim < 2]
    
    adamw_opt = torch.optim.AdamW([
        {'params': adamw_decay_params, 'weight_decay': weight_decay},
        {'params': adamw_nodecay_params, 'weight_decay': 0.0}
    ], lr=lr_adamw)
    
    # Muon optimizer for the bulk of the matrix multiplications
    muon_opt = Muon(muon_params, lr=lr_muon, momentum=0.95) if muon_params else None
    
    return adamw_opt, muon_opt

def train_epoch(model, dataloader, criterion, adamw_opt, muon_opt, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        adamw_opt.zero_grad()
        if muon_opt is not None:
            muon_opt.zero_grad()
            
        logits = model(inputs)
        loss = criterion(logits, targets)
        
        loss.backward()
        
        adamw_opt.step()
        if muon_opt is not None:
            muon_opt.step()
            
        total_loss += loss.item() * inputs.size(0)
        
        preds = logits.argmax(dim=-1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

@torch.no_grad()
def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        logits = model(inputs)
        loss = criterion(logits, targets)
        
        total_loss += loss.item() * inputs.size(0)
        
        preds = logits.argmax(dim=-1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy

def main():
    parser = argparse.ArgumentParser(description="Train Modular Arithmetic Transformer")
    parser.add_argument('--modulo', type=int, default=113, help="Prime number for modulo arithmetic (default: 113 for grokking)")
    parser.add_argument('--train_split', type=float, default=0.5, help="Train split fraction. Low fraction helps show generalization snap (grokking)")
    parser.add_argument('--epochs', type=int, default=1000, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=256, help="Batch size")
    parser.add_argument('--lr_adamw', type=float, default=1e-3, help="Learning rate for AdamW")
    parser.add_argument('--lr_muon', type=float, default=0.02, help="Learning rate for Muon")
    parser.add_argument('--weight_decay', type=float, default=1.0, help="Weight decay for AdamW (high weight decay encourages generalization)")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    # Enable bfloat16 for Muon if on GPU (mac MPS or CUDA)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    torch.manual_seed(args.seed)
    
    # 1. Get Data
    # For a prime like 113, there are 113*113 = 12769 possible equations.
    # We use a fraction for training to observe the generalization leap.
    total_samples = args.modulo * args.modulo
    train_loader, val_loader = get_dataloaders(
        modulo=args.modulo,
        num_samples=total_samples,
        batch_size=args.batch_size,
        train_split=args.train_split,
        seed=args.seed
    )
    print(f"Dataset generated. Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}")
    
    # 2. Initialize Model
    model = ModularArithmeticTransformer(
        modulo=args.modulo,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.0 # Remove dropout for clearer loss curves often needed for modular arithmetic
    ).to(device)
    
    # 3. Optimizers
    adamw_opt, muon_opt = get_optimizers(
        model, 
        lr_adamw=args.lr_adamw, 
        lr_muon=args.lr_muon, 
        weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    
    # 4. Training Loop with Logging
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    pbar = tqdm(range(args.epochs), desc="Training")
    for epoch in pbar:
        train_loss, train_acc = train_epoch(model, train_loader, criterion, adamw_opt, muon_opt, device)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        pbar.set_postfix({
            'T_loss': f'{train_loss:.4f}', 'V_loss': f'{val_loss:.4f}',
            'T_acc': f'{train_acc:.2f}', 'V_acc': f'{val_acc:.2f}'
        })
        
    # 5. Plotting the Grokking/Generalization curves
    print("\nTraining complete. Plotting results...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot Loss (log scale helps see the "snap")
    ax1.plot(train_losses, label='Train Loss', alpha=0.8)
    ax1.plot(val_losses, label='Val Loss', alpha=0.8)
    ax1.set_yscale('log')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross Entropy Loss (Log Scale)')
    ax1.set_title(f'Loss Curve (Modulo {args.modulo}, Split {args.train_split})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot Accuracy
    ax2.plot(train_accs, label='Train Accuracy', alpha=0.8)
    ax2.plot(val_accs, label='Val Accuracy', alpha=0.8)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plot_path = os.path.join(os.path.dirname(__file__), 'training_curves.png')
    plt.savefig(plot_path)
    print(f"Saved training plot to: {plot_path}")
    
if __name__ == "__main__":
    main()
