"""Rebuild frozen *inputs*, never expected outputs, with NumPy 2.3.5 / PCG64.

Source: 12ohan/twotower-research@e42fcec4098b, export_glassweights_bundle.py,
Git blob 5deb839424ee35b33a30335797a70fa11f486bf6, lines 1648–2174.
This is not an MLX run. The original spec records NumPy 2.5.5 / MLX 0.32.4;
every generated model must match its original canonical digest before writing.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261204
ARMS = {"arm1_rope": 80, "arm2_nope": 81, "arm3_dilution": 0, "case_b": 83}


def shapes(arm):
    result = {}
    for tower in ["tower_a", "tower_b"]:
        prefix = f"{tower}.transformer"
        result[f"{prefix}.wte.weight"] = (64, 16)
        result[f"{prefix}.ln_f.weight"] = (16,)
        for layer in range(2):
            for key, dims in {
                "ln_1": (16,), "ln_2": (16,), "attn.c_attn": (48, 16),
                "attn.c_proj": (16, 16), "mlp.up_proj": (48, 16),
                "mlp.gate_proj": (48, 16), "mlp.down_proj": (16, 48),
            }.items():
                result[f"{prefix}.h.{layer}.{key}.weight"] = dims
    if arm != "arm1_rope":
        for key in ["delta", "w_slot"]:
            result[f"dct_slot.{key}"] = (5 if arm == "arm3_dilution" else 4, 16)
    if arm == "arm3_dilution":
        result["d4_u_beta"] = result["d4_u_tau"] = (2, 4)
    if arm == "case_b":
        for layer in range(2):
            for key, dims in {
                "gamma_k": (1, 4, 1, 4), "gamma_v": (1, 4, 1, 4),
                "a_k": (16, 4), "a_v": (16, 4), "b_k": (4, 16), "b_v": (4, 16),
                "alpha": (1, 4, 1, 1), "u_dil": (4, 4), "u_tau": (4,),
            }.items():
                result[f"bridges.{layer}.{key}"] = dims
    return result


def model_bytes(arm):
    rng = np.random.default_rng(SEED + ARMS[arm])
    buf = bytearray(b"TT209M-MINI-F32-V1\n")
    distributions = {
        "d4_u_beta": (.6, .25), "d4_u_tau": (-2.5, .5), "alpha": (.35, .2),
        "u_dil": (-1, .3), "u_tau": (-1.4, .3), "delta": (0, .05), "w_slot": (0, .12),
    }
    for key, dims in sorted(shapes(arm).items()):
        buf.extend(f"{key}|{','.join(map(str, dims))}\n".encode())
        if ".ln_" in key or ".gamma_" in key:
            data = 1 + rng.normal(0, .05, dims)
        else:
            params = distributions.get(key.split(".")[-1], (0, .35 * (1 / math.sqrt(dims[-1]))))
            data = rng.normal(*params, size=dims)
        buf.extend(data.astype("<f4").tobytes())
    return buf


def generate():
    ref = json.loads((HERE / "fixtures/tt209m-reference-math-parity.json").read_bytes())
    buf = bytearray()
    for arm in ARMS:
        data = model_bytes(arm)
        digest = ref["cat08_mini_dual_tower_4arm_forward"]["arms"][arm]["weightsSha256"]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Canonical weight mismatch: {arm}")
        buf.extend(data)
    # D2-reg: Q/K/V_B, c. A's first four K/V rows already exist in category 03.
    rng = np.random.default_rng(SEED + 4)
    buf.extend(rng.normal(0, .5, (3, 4, 4, 4)).astype("<f4").tobytes())
    buf.extend(rng.uniform(0, 2, 16).astype("<f4").tobytes())
    for offset in [70, 71, 72, 73]:
        buf.extend(np.random.default_rng(SEED + offset).random(32).astype("<f8").tobytes())
    # Matched EDLM K=8 draw tape (33 uniform draws: 8 proposals x 4 steps + 1 final selection)
    buf.extend(np.random.default_rng(SEED + 74).random(33).astype("<f8").tobytes())
    return buf


if __name__ == "__main__":
    inputs = generate()
    print(hashlib.sha256(inputs).hexdigest(), len(inputs))
    (HERE / "tt209m-synthetic-v1.bin").write_bytes(inputs)
