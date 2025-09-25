import torch

pl = torch.load('pl.pt')
hf = torch.load('hf.pt')

for name, param in pl.items():
    if name in hf:
        assert torch.allclose(param, hf[name])
    else:
        raise ValueError(f"Parameter {name} not found in hf model")