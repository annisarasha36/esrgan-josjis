import torch

from inference import (
    METHODS,
    load_model,
    run_super_resolution,
    MAX_LR_PIXELS,
    MAX_LR_SIDE
)

print("=" * 65)
print("CLOUD CPU INFERENCE VERIFICATION")
print("=" * 65)

assert not torch.cuda.is_available()
assert MAX_LR_PIXELS == 65536
assert MAX_LR_SIDE == 256
assert torch.get_num_threads() == 2

print("CUDA Available :", torch.cuda.is_available())
print("CPU Threads    :", torch.get_num_threads())
print("Max LR Pixels  :", MAX_LR_PIXELS)
print("Max LR Side    :", MAX_LR_SIDE)

device = "cpu"

rng = torch.Generator().manual_seed(42)

lr = torch.rand(
    (1, 3, 128, 128),
    generator=rng
)

passed = 0

for method in METHODS:

    model = None

    if method != "Bicubic":
        model = load_model(method, device)

    sr, elapsed, mode = run_super_resolution(
        lr,
        method,
        device,
        model
    )

    assert tuple(sr.shape) == (1, 3, 512, 512)
    assert torch.isfinite(sr).all().item()
    assert sr.min().item() >= 0
    assert sr.max().item() <= 1

    print()
    print("Method       :", method)
    print("Device       :", device)
    print("Input Shape  :", tuple(lr.shape))
    print("Output Shape :", tuple(sr.shape))
    print("Inference    :", f"{elapsed:.4f} seconds")
    print("Status       : PASS")

    passed += 1

    del model, sr

print("\n" + "=" * 65)
print(f"Passed: {passed}/{len(METHODS)}")
print("CLOUD CPU INFERENCE: PASS")