"""Compare le modèle torch et l'ONNX sur les mêmes positions externes."""
import numpy as np
import torch

from src.model.arch_v3 import build_v3
from src.train.train import load_checkpoint

CKPT = "docs/mesures/run_small_res8_64/best.pt"
SHARD = "data/ext_20240405/shard_00000.npz"
N = 2000

z = np.load(SHARD)
planes = z["planes"][:N].astype(np.float32)
target = z["pol_idx"][:N, 0].astype(np.int64)

x_nhwc = torch.from_numpy(np.ascontiguousarray(np.transpose(planes, (0, 2, 3, 1))))
x_nchw = torch.from_numpy(np.ascontiguousarray(planes))
mask = torch.ones(N, 1858)

ckpt = load_checkpoint(CKPT, map_location="cpu")
print("clés checkpoint:", [k for k in ckpt.keys()][:8])
print("variant:", ckpt.get("variant"), "arch:", ckpt.get("arch"))
model = build_v3(ckpt.get("variant", "small_res8_64"))
model.load_state_dict(ckpt.get("state_dict", ckpt))
model.eval()

with torch.no_grad():
    out = model(x_nhwc, mask)
    pol = out[0] if isinstance(out, (tuple, list)) else out["policy"]
    acc = (pol.argmax(1).numpy() == target).mean()
    print(f"torch NHWC : top-1 {100*acc:.2f} %")
    print("policy somme:", float(pol.sum(1)[0]))

    try:
        out2 = model(x_nchw, mask)
        pol2 = out2[0] if isinstance(out2, (tuple, list)) else out2["policy"]
        print("torch NCHW : top-1", f"{100*(pol2.argmax(1).numpy()==target).mean():.2f} %")
    except Exception as e:
        print("NCHW refusé:", str(e)[:120])
