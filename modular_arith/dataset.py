import torch
import random
from typing import Tuple
from torch.utils.data import Dataset, DataLoader

def generate_modular_addition_data(
    modulo: int = 10,
    num_samples: int = 100,
    seed: int = 42,
    return_tensors: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a dataset for modular addition.
    
    Args:
        modulo: The modulo to use (numbers will range from 0 to modulo - 1).
        num_samples: How many unique samples to generate. Automatically capped at modulo^2.
        seed: Random seed for reproducibility.
        return_tensors: Whether to return PyTorch tensors or Python lists.
        
    Returns:
        inputs: Shape (N, 3), where each row is [a, b, EQUALS_TOKEN].
        targets: Shape (N,), where each element is the answer c = (a + b) % modulo.
    """
    random.seed(seed)
    
    # We map the EQUALS sign token to the modulo value itself, 
    # since numbers 0 to modulo-1 are taken by the actual numbers.
    equals_token = modulo
    
    # Cap num_samples at the maximum possible unique pairs
    max_samples = modulo * modulo
    if num_samples > max_samples:
        print(f"Warning: num_samples ({num_samples}) exceeds the total possible unique pairs ({max_samples}). Capping at {max_samples}.")
        num_samples = max_samples
        
    # Generate unique pairs to prevent duplicate questions in our dataset
    if num_samples > max_samples // 2:
        # Better to generate all and sample if we want a large portion
        all_pairs = [(i, j) for i in range(modulo) for j in range(modulo)]
        random.shuffle(all_pairs)
        pairs_list = all_pairs[:num_samples]
    else:
        # Randomly sample if we only want a few
        pairs = set()
        while len(pairs) < num_samples:
            i = random.randint(0, modulo - 1)
            j = random.randint(0, modulo - 1)
            pairs.add((i, j))
        pairs_list = list(pairs)
        
    random.shuffle(pairs_list)
    
    inputs = []
    targets = []
    
    for a, b in pairs_list:
        c = (a + b) % modulo
        
        # Sequence format: [a, b, EQUALS]
        inp = [a, b, equals_token]
        # Target format: [ans]
        tgt = c
        
        inputs.append(inp)
        targets.append(tgt)
        
    if return_tensors:
        inputs = torch.tensor(inputs, dtype=torch.long)
        targets = torch.tensor(targets, dtype=torch.long)
        
    return inputs, targets


class ModularArithmeticDataset(Dataset):
    """
    A PyTorch Dataset wrapper for the modular arithmetic data.
    """
    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor):
        self.inputs = inputs
        self.targets = targets
        
    def __len__(self):
        return len(self.inputs)
        
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


def get_dataloaders(modulo: int = 10, num_samples: int = 100, batch_size: int = 32, train_split: float = 0.8, seed: int = 42):
    """
    Utility function to automatically get train and validation dataloaders for the generated data.
    """
    inputs, targets = generate_modular_addition_data(modulo, num_samples, seed)
    
    dataset_size = len(inputs)
    train_size = int(train_split * dataset_size)
    
    # Simple dataset split
    train_inputs, val_inputs = inputs[:train_size], inputs[train_size:]
    train_targets, val_targets = targets[:train_size], targets[train_size:]
    
    train_dataset = ModularArithmeticDataset(train_inputs, train_targets)
    val_dataset = ModularArithmeticDataset(val_inputs, val_targets)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


if __name__ == "__main__":
    print("Generating demo modular arithmetic dataset...")
    
    MODULO = 10
    NUM_SAMPLES = 100
    
    inputs, targets = generate_modular_addition_data(modulo=MODULO, num_samples=NUM_SAMPLES)
    
    print(f"Generated {len(inputs)} equations.")
    print(f"Vocabulary: 0 to {MODULO-1} for numbers, and {MODULO} for the '=' sign.")
    print(f"Vocabulary size: {MODULO + 1}")
    
    print("\nFirst 5 samples:")
    for i in range(min(5, len(inputs))):
        a, b, eq = inputs[i].tolist()
        c = targets[i].item()
        print(f"  Input: [{a}, {b}, {eq}] (meaning: {a} + {b} =)  ---> Target: [{c}] (predict: {c})")
