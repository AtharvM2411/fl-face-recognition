"""
CPU-first federated face-recognition prototype.
- Downloads LFW via scikit-learn on first run.
- Simulates multiple clients in one Python process.
- FedAvg baseline; optional client-update clipping + Gaussian noise.
- Includes a toy pairwise-mask aggregation demonstration for learning only.
  This is NOT production secure aggregation: masks/seeds are generated in the
  coordinator process. Use Flower SecAgg+ for a real protocol.
"""
import argparse
import copy
import random
import time
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def get_device(requested="auto"):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FaceCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 128), nn.ReLU(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


def load_lfw(test_size=0.25, seed=42):
    print("Loading LFW dataset (first run may download files)...")
    data = fetch_lfw_people(
        min_faces_per_person=10, resize=0.5, color=False,
        funneled=True, download_if_missing=True
    )
    x = data.images.astype(np.float32)
    # Normalize pixels to [0, 1]; LFW is grayscale.
    x = x / 255.0 if x.max() > 1.0 else x
    x = x[:, None, :, :]
    y = data.target.astype(np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    return (
        torch.from_numpy(x_train), torch.from_numpy(y_train),
        torch.from_numpy(x_test), torch.from_numpy(y_test),
        len(data.target_names)
    )


def state_to_vector(state):
    return torch.cat([v.detach().cpu().float().reshape(-1) for v in state.values()])


def vector_to_state(vector, reference_state):
    result, offset = OrderedDict(), 0
    for name, tensor in reference_state.items():
        n = tensor.numel()
        result[name] = vector[offset:offset+n].reshape(tensor.shape).to(dtype=tensor.dtype)
        offset += n
    return result


def train_client(global_state, model_factory, x, y, device, epochs=1, batch_size=32, lr=1e-3):
    model = model_factory().to(device)
    model.load_state_dict(global_state)
    loader = DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def make_client_delta(local_state, global_state):
    return OrderedDict((k, local_state[k].float() - global_state[k].float()) for k in global_state)


def clip_and_noise(delta, clip_norm=None, noise_multiplier=0.0):
    """Illustrative update-level clipping/noise; not a complete DP-SGD guarantee."""
    flat = torch.cat([v.reshape(-1) for v in delta.values()])
    if clip_norm is not None:
        norm = torch.linalg.vector_norm(flat)
        scale = min(1.0, float(clip_norm / (norm.item() + 1e-12)))
        flat = flat * scale
    if noise_multiplier > 0:
        if clip_norm is None:
            raise ValueError("Set --clip-norm when using --noise-multiplier.")
        flat = flat + torch.randn_like(flat) * (noise_multiplier * clip_norm)
    return vector_to_state(flat, delta)


def toy_pairwise_mask_sum(vectors, seed=2026):
    """
    Demonstrates cancellation of pairwise masks in a sum.
    WARNING: this is only a toy in-process simulation, not cryptographic SecAgg.
    The coordinator can reconstruct masks because it owns the seed.
    """
    if len(vectors) < 2:
        return vectors[0]
    masked = [v.clone() for v in vectors]
    generator = torch.Generator(device="cpu")
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            generator.manual_seed(seed + i * 1009 + j * 9176)
            mask = torch.randn(vectors[i].shape, generator=generator) * 0.01
            masked[i] += mask
            masked[j] -= mask
    return torch.stack(masked).sum(dim=0)


@torch.no_grad()
def evaluate(model, x, y, device):
    model.eval()
    logits = []
    loader = DataLoader(TensorDataset(x, y), batch_size=128)
    for xb, _ in loader:
        logits.append(model(xb.to(device)).cpu())
    pred = torch.cat(logits).argmax(dim=1).numpy()
    return accuracy_score(y.numpy(), pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--secure-demo", action="store_true",
                        help="Run toy pairwise masking demo (NOT production security).")
    parser.add_argument("--clip-norm", type=float, default=None)
    parser.add_argument("--noise-multiplier", type=float, default=0.0)
    args = parser.parse_args()

    if args.clients < 2:
        raise ValueError("Use at least two clients.")
    device = get_device(args.device)
    print(f"Device: {device}")
    x_train, y_train, x_test, y_test, num_classes = load_lfw()
    rng = np.random.default_rng(42)
    indices = rng.permutation(len(y_train))
    client_indices = np.array_split(indices, args.clients)
    client_data = [(x_train[idx], y_train[idx]) for idx in client_indices]
    model_factory = lambda: FaceCNN(num_classes)
    global_model = model_factory()
    global_state = OrderedDict((k, v.detach().cpu().clone())
                               for k, v in global_model.state_dict().items())

    print(f"Training samples: {len(y_train)} | Test samples: {len(y_test)}")
    print(f"Clients: {args.clients} | Classes: {num_classes}")
    for rnd in range(1, args.rounds + 1):
        started = time.time()
        deltas, weights = [], []
        for client_id, (cx, cy) in enumerate(client_data, start=1):
            local_state = train_client(
                global_state, model_factory, cx, cy, device,
                epochs=args.local_epochs, batch_size=args.batch_size
            )
            delta = make_client_delta(local_state, global_state)
            delta = clip_and_noise(
                delta, clip_norm=args.clip_norm,
                noise_multiplier=args.noise_multiplier
            )
            deltas.append(state_to_vector(delta))
            weights.append(len(cy))
            print(f"  client {client_id}: trained on {len(cy)} samples")

        total = sum(weights)
        weighted = [d * (w / total) for d, w in zip(deltas, weights)]
        if args.secure_demo:
            # Aggregation gets only a sum in this demonstration. This is NOT
            # secure against a real coordinator; use Flower SecAgg+ in deployment.
            aggregate = toy_pairwise_mask_sum(weighted)
        else:
            aggregate = torch.stack(weighted).sum(dim=0)

        delta_state = vector_to_state(aggregate, global_state)
        global_state = OrderedDict(
            (k, global_state[k] + delta_state[k]) for k in global_state
        )
        global_model.load_state_dict(global_state)
        acc = evaluate(global_model.to(device), x_test, y_test, device)
        print(f"Round {rnd}/{args.rounds} | test accuracy={acc:.4f} "
              f"| elapsed={time.time()-started:.1f}s")

    os.makedirs("results", exist_ok=True)
    torch.save(global_state, "results/global_model.pt")
    print("Saved model: results/global_model.pt")
    print("NOTE: update clipping/noise here is illustrative, not a formal DP guarantee.")
    if args.secure_demo:
        print("NOTE: toy masking is NOT production secure aggregation; use Flower SecAgg+.")


if __name__ == "__main__":
    import os
    # Required for Windows multiprocessing-safe entry point; this demo itself is sequential.
    main()
