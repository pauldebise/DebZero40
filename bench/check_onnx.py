"""Vérifie l'ONNX exporté sur les positions externes : top-1 et latence réelle (batch 1)."""
import time

import numpy as np
import onnxruntime as ort

ONNX = "docs/mesures/run_small_res8_64/small_res8_64_best.onnx"
SHARD = "data/ext_20240405/shard_00000.npz"
N = 5000


def main():
    z = np.load(SHARD)
    planes = np.ascontiguousarray(np.transpose(z["planes"][:N].astype(np.float32), (0, 2, 3, 1)))
    pol_idx, pol_prob, pol_len = z["pol_idx"][:N], z["pol_prob"][:N], z["pol_len"][:N]
    wdl = z["wdl"][:N]
    # cible = le coup le plus probable de la distribution enregistrée
    target = np.array([pol_idx[r, int(np.argmax(pol_prob[r, :pol_len[r]]))] for r in range(N)])
    mask = np.zeros((N, 1858), dtype=np.float32)
    for r in range(N):
        mask[r, pol_idx[r, :pol_len[r]]] = 1.0

    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    names = {i.name: i for i in sess.get_inputs()}
    print("entrées:", [(n, i.shape) for n, i in names.items()])

    # 1) exactitude par lots
    ok = 0
    B = 128
    for i in range(0, N, B):
        p, v, _ = sess.run(["policy", "wdl", "mlh"], {"input": planes[i:i + B], "legal_mask": mask[i:i + B]})
        ok += int((p.argmax(1) == target[i:i + B]).sum())
    acc = 100 * ok / N
    wdl_ok = 100 * np.mean(
        np.concatenate([sess.run(["wdl"], {"input": planes[i:i + B], "legal_mask": mask[i:i + B]})[0]
                        for i in range(0, N, B)]).argmax(1) == wdl.argmax(1))
    print(f"top-1 ONNX  : {acc:.2f} % sur {N} positions")
    print(f"WDL ONNX    : {wdl_ok:.2f} %")

    # 2) latence réelle en jeu : une position à la fois
    M = 400
    for _ in range(5):
        sess.run(None, {"input": planes[:1], "legal_mask": mask[:1]})
    t0 = time.perf_counter()
    for i in range(M):
        sess.run(None, {"input": planes[i:i + 1], "legal_mask": mask[i:i + 1]})
    dt = time.perf_counter() - t0
    print(f"latence     : {1000*dt/M:.3f} ms/position (batch 1, comme en partie)")
    print(f"débit       : {M/dt:.0f} positions/s")


if __name__ == "__main__":
    main()
