"""Run ONCE while online. Saves ImageNet ResNet-34 weights for offline training."""
from pathlib import Path
import torch
from torchvision.models import ResNet34_Weights

out = Path('weights')
out.mkdir(exist_ok=True)
path = out / 'resnet34_imagenet1k_v1.pth'
state = ResNet34_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
torch.save(state, path)
print('Saved:', path.resolve(), 'size MB:', round(path.stat().st_size / 1024**2, 1))
