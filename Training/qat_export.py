"""
Phase 3 Step 1:
1. Loads FP32 runs/fpga_platenet_v1/best.pt and folds all Conv2d+BatchNorm2d layers.
2. Runs INT8/UINT8 Quantization-Aware Training (QAT) for ~40 epochs on CUDA.
3. Exports per-channel INT8 weights, INT32 biases, and (mult_u16, shift_u5) requant
   tables as Quartus .mif/.hex files + layer_manifest.json.
4. Verifies a bit-exact pure-integer NumPy forward pass on Val and dumps layer-by-layer
   golden tensors for ModelSim testbenches.
"""

from __future__ import annotations
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ov7670_gpu import GPUOV7670Simulator
from train_terrareader import (
    FPGAPlateNet,
    PlateDataset,
    compute_loss,
    evaluate,
    decode_top1,
    quad_iou,
    save_val_grid,
    IN_W,
    IN_H,
)

SCALE_IN = 1.0 / 255.0
SCALE_ACT = 6.0 / 255.0
SCALE_HEAD = 1.0 / 2048.0  # Q4.11 signed int16


# ---------------------------------------------------------------------------
# 1. Fake-Quantized Folded Conv Layers & QAT Model
# ---------------------------------------------------------------------------
def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    max_val = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    scale = max_val / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()


def fake_quant_uint8(x: torch.Tensor, max_range: float) -> torch.Tensor:
    scale = max_range / 255.0
    x_c = torch.clamp(x, 0.0, max_range)
    x_q = torch.round(x_c / scale) * scale
    return x_c + (x_q - x_c).detach()


def fake_quant_q4_11(x: torch.Tensor) -> torch.Tensor:
    x_c = torch.clamp(x, -16.0, 32767.0 * SCALE_HEAD)
    x_q = torch.round(x_c / SCALE_HEAD) * SCALE_HEAD
    return x_c + (x_q - x_c).detach()


class QConv2d(nn.Module):
    """BN-folded Conv2d with per-channel INT8 weight STE and UINT8 ReLU6 (or Q4.11 head)."""
    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None, is_head: bool = False):
        super().__init__()
        self.stride = conv.stride[0]
        self.padding = conv.padding[0]
        self.groups = conv.groups
        self.kernel_size = conv.kernel_size[0]
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.is_head = is_head

        if bn is not None:
            w_fold, b_fold = self._fold_bn(conv, bn)
        else:
            w_fold = conv.weight.detach().clone()
            b_fold = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(conv.out_channels)

        self.weight = nn.Parameter(w_fold)
        self.bias = nn.Parameter(b_fold)

    @staticmethod
    def _fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        w = conv.weight.detach().float()
        gamma = bn.weight.detach().float()
        beta = bn.bias.detach().float()
        mean = bn.running_mean.detach().float()
        var = bn.running_var.detach().float()
        inv_std = gamma / torch.sqrt(var + bn.eps)

        w_fold = w * inv_std.view(-1, 1, 1, 1)
        b_orig = conv.bias.detach().float() if conv.bias is not None else torch.zeros_like(mean)
        b_fold = (b_orig - mean) * inv_std + beta
        return w_fold, b_fold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_weight_per_channel(self.weight)
        y = F.conv2d(x, w_q, self.bias, stride=self.stride, padding=self.padding, groups=self.groups)
        if self.is_head:
            return fake_quant_q4_11(y)
        return fake_quant_uint8(y, 6.0)


class QATFPGAPlateNet(nn.Module):
    """Flat 16-layer BN-folded QAT equivalent of FPGAPlateNet."""
    def __init__(self, fp32_model: FPGAPlateNet):
        super().__init__()
        fp32_model.eval()
        layers: list[tuple[str, QConv2d]] = []

        # L00: Stem
        layers.append(("L00_stem", QConv2d(fp32_model.stem[0], fp32_model.stem[1], is_head=False)))

        # L01..L14: DSConvBlocks (each has DW ConvBNReLU6 + PW ConvBNReLU6)
        idx = 1
        for blk in fp32_model.features:
            dw_seq, pw_seq = blk[0], blk[1]
            layers.append((f"L{idx:02d}_dw", QConv2d(dw_seq[0], dw_seq[1], is_head=False)))
            idx += 1
            layers.append((f"L{idx:02d}_pw", QConv2d(pw_seq[0], pw_seq[1], is_head=False)))
            idx += 1

        # L15: Head
        layers.append((f"L{idx:02d}_head", QConv2d(fp32_model.head, None, is_head=True)))

        self.layer_names = [name for name, _ in layers]
        self.layers = nn.ModuleList([mod for _, mod in layers])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = fake_quant_uint8(x, 1.0)
        for layer in self.layers:
            x = layer(x)
        return x


# ---------------------------------------------------------------------------
# 2. Fixed-Point Parameter Packing & Quartus MIF / HEX Writers
# ---------------------------------------------------------------------------
def quantize_multiplier(real_mult: float) -> tuple[int, int]:
    """Finds (mult_u16, shift_u5) such that mult / (2**shift) ~= real_mult with mult in [16384, 32767]."""
    if real_mult <= 0.0:
        return 0, 0
    shift = 0
    m = real_mult
    while m < 16384.0 and shift < 31:
        m *= 2.0
        shift += 1
    while m >= 32768.0 and shift > 0:
        m *= 0.5
        shift -= 1
    mult = int(np.clip(round(m), 0, 65535))
    return mult, shift


def write_mif(path: Path, values: list[int], width_bits: int) -> None:
    mask = (1 << width_bits) - 1
    hex_digits = width_bits // 4
    lines = [
        f"WIDTH={width_bits};",
        f"DEPTH={len(values)};",
        "ADDRESS_RADIX=UNS;",
        "DATA_RADIX=HEX;",
        "CONTENT BEGIN",
    ]
    for addr, v in enumerate(values):
        lines.append(f"    {addr} : {v & mask:0{hex_digits}X};")
    lines.append("END;")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_hex(path: Path, values: list[int], width_bits: int) -> None:
    mask = (1 << width_bits) - 1
    hex_digits = width_bits // 4
    path.write_text("\n".join(f"{v & mask:0{hex_digits}X}" for v in values) + "\n", encoding="utf-8")


def export_integer_model(qat_model: QATFPGAPlateNet, export_dir: Path) -> list[dict]:
    export_dir.mkdir(parents=True, exist_ok=True)
    qat_model.eval()

    all_weights: list[int] = []
    all_biases: list[int] = []
    all_requant: list[int] = []  # Packed 32-bit: {11'b0, shift[4:0], mult[15:0]}
    manifest: list[dict] = []
    runtime_layers: list[dict] = []

    s_in = SCALE_IN
    for name, layer in zip(qat_model.layer_names, qat_model.layers):
        s_out = SCALE_HEAD if layer.is_head else SCALE_ACT
        w_f = layer.weight.detach().cpu().numpy().astype(np.float64)
        b_f = layer.bias.detach().cpu().numpy().astype(np.float64)

        c_out = w_f.shape[0]
        max_abs = np.maximum(np.abs(w_f).max(axis=(1, 2, 3)), 1e-8)
        s_w = max_abs / 127.0

        w_q = np.clip(np.round(w_f / s_w[:, None, None, None]), -127, 127).astype(np.int8)
        b_q = np.round(b_f / (s_in * s_w)).astype(np.int32)

        mults = np.zeros(c_out, dtype=np.int64)
        shifts = np.zeros(c_out, dtype=np.int64)
        packed_rq = []
        for c in range(c_out):
            m, sh = quantize_multiplier((s_in * s_w[c]) / s_out)
            mults[c] = m
            shifts[c] = sh
            packed_rq.append(((sh & 0x1F) << 16) | (m & 0xFFFF))

        w_offset = len(all_weights)
        b_offset = len(all_biases)
        rq_offset = len(all_requant)

        all_weights.extend(int(v) for v in w_q.reshape(-1))
        all_biases.extend(int(v) for v in b_q.reshape(-1))
        all_requant.extend(packed_rq)

        meta = {
            "name": name,
            "in_channels": layer.in_channels,
            "out_channels": layer.out_channels,
            "kernel_size": layer.kernel_size,
            "stride": layer.stride,
            "padding": layer.padding,
            "groups": layer.groups,
            "is_head": layer.is_head,
            "weight_shape": list(w_q.shape),
            "weight_offset": w_offset,
            "weight_count": int(w_q.size),
            "bias_offset": b_offset,
            "requant_offset": rq_offset,
            "s_in": s_in,
            "s_out": s_out,
        }
        manifest.append(meta)
        runtime_layers.append({
            **meta,
            "w_q": w_q,
            "b_q": b_q,
            "mults": mults,
            "shifts": shifts,
        })
        s_in = s_out

    write_mif(export_dir / "weights.mif", all_weights, 8)
    write_hex(export_dir / "weights.hex", all_weights, 8)
    write_mif(export_dir / "biases.mif", all_biases, 32)
    write_hex(export_dir / "biases.hex", all_biases, 32)
    write_mif(export_dir / "requant.mif", all_requant, 32)
    write_hex(export_dir / "requant.hex", all_requant, 32)

    (export_dir / "layer_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    np.savez(
        export_dir / "int8_model.npz",
        weights=np.array(all_weights, dtype=np.int8),
        biases=np.array(all_biases, dtype=np.int32),
        requant=np.array(all_requant, dtype=np.uint32),
    )

    print(
        f"\nExported Quartus artifacts -> {export_dir}/\n"
        f"  weights.mif/.hex : {len(all_weights):,} bytes ({len(all_weights)/1024:.2f} KB)\n"
        f"  biases.mif/.hex  : {len(all_biases):,} x 32-bit ({len(all_biases)*4/1024:.2f} KB)\n"
        f"  requant.mif/.hex : {len(all_requant):,} x 32-bit ({len(all_requant)*4/1024:.2f} KB)"
    )
    return runtime_layers


def load_integer_model(export_dir: Path) -> list[dict]:
    manifest = json.loads((export_dir / "layer_manifest.json").read_text(encoding="utf-8"))
    npz = np.load(export_dir / "int8_model.npz")
    weights = npz["weights"]
    biases = npz["biases"]
    requant = npz["requant"]

    layers = []
    for meta in manifest:
        c_out = meta["out_channels"]
        w_q = weights[meta["weight_offset"] : meta["weight_offset"] + meta["weight_count"]].reshape(meta["weight_shape"])
        b_q = biases[meta["bias_offset"] : meta["bias_offset"] + c_out]
        rq = requant[meta["requant_offset"] : meta["requant_offset"] + c_out]
        layers.append({
            **meta,
            "w_q": w_q,
            "b_q": b_q,
            "mults": (rq & 0xFFFF).astype(np.int64),
            "shifts": ((rq >> 16) & 0x1F).astype(np.int64),
        })
    return layers


# ---------------------------------------------------------------------------
# 3. Bit-Exact Pure-Integer NumPy Reference Engine (Matches Verilog MAC/Shift)
# ---------------------------------------------------------------------------
def pure_int8_forward(
    img_u8_chw: np.ndarray,
    layers: list[dict],
    dump_dir: Path | None = None,
) -> np.ndarray:
    """
    Runs bit-exact UINT8 x INT8 -> INT32 -> (mult_u16, shift_u5) -> UINT8/INT16 inference.
    img_u8_chw: [3, 240, 320] uint8 RGB array.
    Returns float32 [9, 15, 20] decoded from the final Q4.11 INT16 head output.
    """
    x = img_u8_chw.astype(np.int64)
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        np.save(dump_dir / "input_u8_chw.npy", img_u8_chw)
        write_hex(dump_dir / "input_u8_hwc.hex", img_u8_chw.transpose(1, 2, 0).reshape(-1).tolist(), 8)

    for layer in layers:
        w = layer["w_q"].astype(np.int64)
        b = layer["b_q"].astype(np.int64)[:, None, None]
        k = layer["kernel_size"]
        s = layer["stride"]
        p = layer["padding"]
        g = layer["groups"]

        if k == 1 and s == 1 and p == 0:
            c_out, c_in = w.shape[0], w.shape[1]
            h, wd = x.shape[1], x.shape[2]
            acc = (w.reshape(c_out, c_in) @ x.reshape(c_in, -1)).reshape(c_out, h, wd) + b
        else:
            x_pad = np.pad(x, ((0, 0), (p, p), (p, p)), mode="constant", constant_values=0)
            win = sliding_window_view(x_pad, (k, k), axis=(1, 2))[:, ::s, ::s, :, :]
            if g == layer["in_channels"]:
                acc = np.einsum("chwkl,ckl->chw", win, w[:, 0], optimize=True) + b
            else:
                acc = np.einsum("ihwkl,oikl->ohw", win, w, optimize=True) + b

        # Requantize: (acc * mult + 2^(shift-1)) >> shift
        mults = layer["mults"][:, None, None]
        shifts = layer["shifts"][:, None, None]
        round_add = np.where(shifts > 0, np.left_shift(1, np.maximum(shifts - 1, 0)), 0)
        scaled = (acc * mults + round_add) >> shifts

        if layer["is_head"]:
            out_i16 = np.clip(scaled, -32768, 32767).astype(np.int16)
            if dump_dir is not None:
                np.save(dump_dir / f"{layer['name']}_q4_11_i16.npy", out_i16)
                write_hex(dump_dir / f"{layer['name']}_q4_11_i16.hex", out_i16.reshape(-1).tolist(), 16)
            return out_i16.astype(np.float32) * SCALE_HEAD
        else:
            out_u8 = np.clip(scaled, 0, 255).astype(np.uint8)
            if dump_dir is not None:
                np.save(dump_dir / f"{layer['name']}_u8.npy", out_u8)
            x = out_u8.astype(np.int64)

    raise RuntimeError("No head layer found in integer model.")


def verify_integer_on_ov7670_val(dataset_dir: Path, layers: list[dict], golden_dir: Path) -> None:
    val_img_dir = dataset_dir / "images" / "val"
    val_lbl_dir = dataset_dir / "labels" / "val"

    ov_ious, ov_errs, ov_hits, ov_n = [], [], 0, 0
    neg_fp, neg_n = 0, 0
    dumped = False

    for img_path in sorted(val_img_dir.glob("ov7670_*")):
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()] if lbl_path.exists() else []

        img_bgr = cv2.imread(str(img_path))
        img_320 = cv2.resize(img_bgr, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        img_u8_chw = np.ascontiguousarray(cv2.cvtColor(img_320, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))

        dump = golden_dir if (not dumped and lines) else None
        pred_f = pure_int8_forward(img_u8_chw, layers, dump_dir=dump)
        if dump is not None:
            dumped = True
            print(f"Dumped ModelSim golden layer tensors for {img_path.name} -> {golden_dir}/")

        conf, pred_q = decode_top1(pred_f)
        if not lines:
            neg_n += 1
            if conf >= 0.5:
                neg_fp += 1
            continue

        gt_q = np.array([float(v) for v in lines[0].split()[1:]], dtype=np.float32).reshape(4, 2)
        diff_px = (pred_q - gt_q) * np.array([640.0, 480.0], dtype=np.float32)
        ov_errs.append(float(np.linalg.norm(diff_px, axis=1).mean()))
        ov_ious.append(quad_iou(pred_q, gt_q))
        ov_n += 1
        if conf >= 0.5:
            ov_hits += 1

    print(
        f"\nBit-Exact Pure-INT8 NumPy Verification (OV7670 Val):\n"
        f"  Positives ({ov_n}): IoU={np.mean(ov_ious):.3f} | err={np.mean(ov_errs):.1f}px | rec={ov_hits/max(ov_n,1):.2f}\n"
        f"  Negatives ({neg_n}): FPR={neg_fp/max(neg_n,1):.2f}"
    )


# ---------------------------------------------------------------------------
# 4. Main QAT Loop
# ---------------------------------------------------------------------------
def main():
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description="INT8 QAT fine-tuning + Quartus MIF/HEX export.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset_v1"))
    parser.add_argument("--fp32-ckpt", type=Path, default=Path("runs/fpga_platenet_v1/best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/fpga_platenet_qat"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    fp32_model = FPGAPlateNet().to(device)
    ckpt = torch.load(args.fp32_ckpt, map_location=device, weights_only=False)
    fp32_model.load_state_dict(ckpt["model_state"])
    print(f"Loaded FP32 baseline from {args.fp32_ckpt} (epoch {ckpt['epoch']})")

    qat_model = QATFPGAPlateNet(fp32_model).to(device)
    gpu_sim = GPUOV7670Simulator().to(device)

    train_ds = PlateDataset(args.dataset_dir, "train", train=True, paste_prob=0.15)
    val_ds = PlateDataset(args.dataset_dir, "val", train=False, paste_prob=0.0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    # Epoch 0: Zero-shot PTQ score before fine-tuning
    m0 = evaluate(qat_model, gpu_sim, val_loader, device)
    print(
        f"Ep 000/{args.epochs} (PTQ)  | "
        f"Sim: IoU={m0['sim_iou']:.3f} err={m0['sim_err_px']:.1f}px rec={m0['sim_recall']:.2f} | "
        f"OV7670: IoU={m0['ov_iou']:.3f} err={m0['ov_err_px']:.1f}px rec={m0['ov_recall']:.2f} | "
        f"NegFPR={m0['neg_fpr']:.2f}"
    )

    optimizer = torch.optim.AdamW(qat_model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    best_score = 0.55 * m0["ov_iou"] + 0.45 * m0["sim_iou"] - 0.15 * m0["neg_fpr"]
    torch.save({"epoch": 0, "model_state": qat_model.state_dict()}, args.out_dir / "best_qat.pt")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        qat_model.train()
        tot_loss = 0.0

        for imgs_u8, t_obj, t_reg, _, is_ov, _, _ in train_loader:
            imgs = gpu_sim(imgs_u8.to(device), is_ov, deterministic=False)
            optimizer.zero_grad(set_to_none=True)
            pred = qat_model(imgs)
            loss, _, _ = compute_loss(pred, t_obj.to(device), t_reg.to(device))
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()

        scheduler.step()
        dt = time.perf_counter() - t0

        if epoch % 5 == 0 or epoch == args.epochs:
            m = evaluate(qat_model, gpu_sim, val_loader, device)
            score = 0.55 * m["ov_iou"] + 0.45 * m["sim_iou"] - 0.15 * m["neg_fpr"]
            print(
                f"Ep {epoch:03d}/{args.epochs} ({dt:4.1f}s) | loss={tot_loss/len(train_loader):.3f} | "
                f"Sim: IoU={m['sim_iou']:.3f} err={m['sim_err_px']:.1f}px rec={m['sim_recall']:.2f} | "
                f"OV7670: IoU={m['ov_iou']:.3f} err={m['ov_err_px']:.1f}px rec={m['ov_recall']:.2f} | "
                f"NegFPR={m['neg_fpr']:.2f}"
            )
            if score > best_score:
                best_score = score
                torch.save({"epoch": epoch, "model_state": qat_model.state_dict()}, args.out_dir / "best_qat.pt")
                save_val_grid(m["vis"], args.out_dir / "best_qat_ov7670_val.jpg")

    # Reload best QAT checkpoint, export Quartus files, and run bit-exact NumPy check
    best_ckpt = torch.load(args.out_dir / "best_qat.pt", map_location=device, weights_only=False)
    qat_model.load_state_dict(best_ckpt["model_state"])
    print(f"\nUsing best QAT checkpoint from epoch {best_ckpt['epoch']} for hardware export.")

    export_dir = args.out_dir / "export"
    int_layers = export_integer_model(qat_model, export_dir)
    verify_integer_on_ov7670_val(args.dataset_dir, int_layers, export_dir / "golden_frame_0")


if __name__ == "__main__":
    main()