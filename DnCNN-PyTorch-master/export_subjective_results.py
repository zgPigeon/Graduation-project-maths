import argparse
import math
from collections import OrderedDict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from models import DnCNN


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export clean/noisy/denoised comparison images for thesis subjective evaluation."
    )
    parser.add_argument("--test_data", default="Set12", choices=["Set12", "Set68"])
    parser.add_argument("--noise", type=float, default=25.0, help="Gaussian noise level, e.g. 25.")
    parser.add_argument("--seed", type=int, default=1234, help="Fixed seed makes noisy images reproducible.")
    parser.add_argument("--num_of_layers", type=int, default=17)
    parser.add_argument(
        "--final_logdir",
        default="logs_dncnn_final2",
        help="Folder containing net.pth for the improved/final model.",
    )
    parser.add_argument(
        "--baseline_logdir",
        default="logs/DnCNN-S-25",
        help="Folder containing net.pth for the baseline DnCNN model.",
    )
    parser.add_argument(
        "--outdir",
        default="subjective_results",
        help="Output folder for exported images.",
    )
    parser.add_argument(
        "--max_grid_images",
        type=int,
        default=4,
        help="How many images to include in the summary grid.",
    )
    parser.add_argument("--no_tta", action="store_true", help="Disable test-time augmentation.")
    return parser.parse_args()


def psnr(img, ref):
    mse = np.mean((img.astype(np.float32) - ref.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * math.log10(1.0 / math.sqrt(mse))


def read_gray_image(path):
    # cv2.imread may fail on Windows paths containing Chinese characters.
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image.astype(np.float32) / 255.0


def to_tensor(image, device):
    return torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0).to(device)


def to_uint8(image):
    return np.clip(image * 255.0, 0, 255).round().astype(np.uint8)


def load_model(logdir, num_of_layers, device):
    model = DnCNN(channels=1, num_of_layers=num_of_layers).to(device)
    state_path = Path(logdir) / "net.pth"
    state_dict = torch.load(state_path, map_location=device)

    cleaned_state = OrderedDict()
    for key, value in state_dict.items():
        cleaned_state[key[7:] if key.startswith("module.") else key] = value

    model.load_state_dict(cleaned_state)
    model.eval()
    return model


def denoise(model, noisy_tensor, use_tta):
    with torch.no_grad():
        if not use_tta:
            return torch.clamp(noisy_tensor - model(noisy_tensor), 0.0, 1.0)

        outputs = []

        out = torch.clamp(noisy_tensor - model(noisy_tensor), 0.0, 1.0)
        outputs.append(out)

        noisy_flip = torch.flip(noisy_tensor, dims=[3])
        out_flip = torch.clamp(noisy_flip - model(noisy_flip), 0.0, 1.0)
        outputs.append(torch.flip(out_flip, dims=[3]))

        noisy_flip = torch.flip(noisy_tensor, dims=[2])
        out_flip = torch.clamp(noisy_flip - model(noisy_flip), 0.0, 1.0)
        outputs.append(torch.flip(out_flip, dims=[2]))

        noisy_rot = torch.rot90(noisy_tensor, 1, [2, 3])
        out_rot = torch.clamp(noisy_rot - model(noisy_rot), 0.0, 1.0)
        outputs.append(torch.rot90(out_rot, -1, [2, 3]))

        return torch.mean(torch.stack(outputs), dim=0)


def tensor_to_image(tensor):
    return tensor.squeeze().detach().cpu().numpy().astype(np.float32)


def save_image(path, image):
    suffix = Path(path).suffix or ".png"
    success, encoded = cv2.imencode(suffix, to_uint8(image))
    if not success:
        raise RuntimeError(f"Could not encode image: {path}")
    encoded.tofile(str(path))


def save_comparison(path, panels):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.2))
    if len(panels) == 1:
        axes = [axes]

    for axis, (title, image) in zip(axes, panels):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1)
        axis.set_title(title, fontsize=12)
        axis.axis("off")

    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_summary_grid(path, rows):
    columns = ["Original", "Noisy", "DnCNN", "Improved DnCNN"]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(13.2, 3.15 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index, row in enumerate(rows):
        for col_index, column in enumerate(columns):
            axis = axes[row_index, col_index]
            axis.imshow(row[column], cmap="gray", vmin=0, vmax=1)
            if row_index == 0:
                axis.set_title(column, fontsize=12)
            axis.axis("off")
        axes[row_index, 0].set_ylabel(row["name"], fontsize=11, rotation=0, labelpad=32, va="center")

    fig.tight_layout(pad=0.5)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    repo_dir = Path(__file__).resolve().parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_tta = not args.no_tta

    baseline_model = load_model(repo_dir / args.baseline_logdir, args.num_of_layers, device)
    final_model = load_model(repo_dir / args.final_logdir, args.num_of_layers, device)

    input_dir = repo_dir / "data" / args.test_data
    output_dir = repo_dir / args.outdir / f"{args.test_data}_sigma{int(args.noise)}"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(input_dir.glob("*.png"))
    rng = np.random.default_rng(args.seed)
    summary_rows = []
    csv_lines = ["image,noisy_psnr,baseline_psnr,final_psnr"]

    for image_path in image_paths:
        clean = read_gray_image(image_path)
        noise = rng.normal(0, args.noise / 255.0, clean.shape).astype(np.float32)
        noisy = np.clip(clean + noise, 0.0, 1.0)
        noisy_tensor = to_tensor(noisy, device)

        baseline = tensor_to_image(denoise(baseline_model, noisy_tensor, use_tta))
        final = tensor_to_image(denoise(final_model, noisy_tensor, use_tta))

        noisy_score = psnr(noisy, clean)
        baseline_score = psnr(baseline, clean)
        final_score = psnr(final, clean)

        stem = image_path.stem
        save_image(output_dir / f"{stem}_original.png", clean)
        save_image(output_dir / f"{stem}_noisy_sigma{int(args.noise)}.png", noisy)
        save_image(output_dir / f"{stem}_denoised_dncnn.png", baseline)
        save_image(output_dir / f"{stem}_denoised_improved.png", final)
        save_comparison(
            output_dir / f"{stem}_comparison.png",
            [
                ("Original", clean),
                (f"Noisy\nPSNR={noisy_score:.2f} dB", noisy),
                (f"DnCNN\nPSNR={baseline_score:.2f} dB", baseline),
                (f"Improved DnCNN\nPSNR={final_score:.2f} dB", final),
            ],
        )

        csv_lines.append(f"{stem},{noisy_score:.4f},{baseline_score:.4f},{final_score:.4f}")
        if len(summary_rows) < args.max_grid_images:
            summary_rows.append(
                {
                    "name": stem,
                    "Original": clean,
                    "Noisy": noisy,
                    "DnCNN": baseline,
                    "Improved DnCNN": final,
                }
            )

        print(
            f"{stem}: noisy={noisy_score:.2f} dB, "
            f"DnCNN={baseline_score:.2f} dB, improved={final_score:.2f} dB"
        )

    (output_dir / "psnr_summary.csv").write_text("\n".join(csv_lines), encoding="utf-8")
    if summary_rows:
        save_summary_grid(output_dir / "summary_grid.png", summary_rows)

    print(f"\nSaved subjective comparison images to: {output_dir}")
    print(f"Device: {device}, TTA: {'on' if use_tta else 'off'}")


if __name__ == "__main__":
    main()
