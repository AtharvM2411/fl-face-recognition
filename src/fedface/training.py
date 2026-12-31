"""
Reusable, strategy-agnostic local PyTorch training for federated learning.

A Flower client can call LocalTrainer.fit(), then export the model state with
get_model_parameters(). The federated strategy (FedAvg, FedProx, FedAdam,
SecAgg+, etc.) remains outside this module.

Expected DataLoader batches are (inputs, labels). By default, the model must
return class logits and CrossEntropyLoss is used. Supply a custom criterion
for a different face-recognition training objective.
"""
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class TrainingConfig:
    """Configuration for one client's local training."""
    epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    device: Optional[str] = None
    grad_clip_norm: Optional[float] = None


class LocalTrainer:
    """Train a model on one client's local DataLoader."""

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainingConfig] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        criterion: Optional[Callable] = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()
        self.device = torch.device(
            self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = optimizer or torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def _move_batch(self, batch: Sequence[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError("Each batch must contain at least (inputs, labels).")
        inputs, labels = batch[0], batch[1]
        if not torch.is_tensor(inputs) or not torch.is_tensor(labels):
            raise TypeError("Inputs and labels must be PyTorch tensors.")
        return inputs.to(self.device), labels.to(self.device)

    def _run_epoch(self, loader: DataLoader, training: bool) -> Dict[str, Any]:
        self.model.train(training)
        total_loss = 0.0
        total_correct = 0
        total_examples = 0
        accuracy_available = True

        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in loader:
                inputs, labels = self._move_batch(batch)
                batch_size = int(labels.shape[0])

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)

                if training:
                    loss.backward()
                    if self.config.grad_clip_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.grad_clip_norm
                        )
                    self.optimizer.step()

                total_loss += float(loss.detach().item()) * batch_size
                total_examples += batch_size

                if (
                    outputs.ndim >= 2
                    and labels.ndim == 1
                    and outputs.shape[0] == labels.shape[0]
                ):
                    total_correct += int(
                        (outputs.argmax(dim=1) == labels).sum().item()
                    )
                else:
                    accuracy_available = False

        if total_examples == 0:
            raise ValueError("The supplied DataLoader produced no examples.")

        return {
            "loss": total_loss / total_examples,
            "accuracy": (
                total_correct / total_examples if accuracy_available else None
            ),
            "num_examples": total_examples,
        }

    def fit(self, train_loader: DataLoader) -> Dict[str, Any]:
        """Run configured local epochs and return final metrics plus history."""
        if self.config.epochs < 1:
            raise ValueError("TrainingConfig.epochs must be at least 1.")

        history = []
        for epoch in range(self.config.epochs):
            metrics = self._run_epoch(train_loader, training=True)
            history.append({"epoch": epoch + 1, **metrics})

        return {
            **history[-1],
            "epochs_completed": self.config.epochs,
            "history": history,
        }

    def evaluate(self, data_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate without updating model parameters."""
        return self._run_epoch(data_loader, training=False)


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """
    Export model.state_dict() as an ordered list of NumPy arrays for Flower.

    Both parameters and buffers (e.g. BatchNorm running statistics) are
    included, preserving the state_dict order.
    """
    return [
        tensor.detach().cpu().numpy().copy()
        for tensor in model.state_dict().values()
    ]


def set_model_parameters(
    model: nn.Module, parameters: Sequence[np.ndarray]
) -> None:
    """Load an ordered NumPy parameter list into a model's state_dict."""
    state = model.state_dict()
    keys = list(state.keys())

    if len(parameters) != len(keys):
        raise ValueError(
            f"Received {len(parameters)} arrays; model expects {len(keys)}."
        )

    new_state = {}
    for key, array in zip(keys, parameters):
        current = state[key]
        incoming = torch.as_tensor(np.asarray(array), device=current.device)
        if tuple(incoming.shape) != tuple(current.shape):
            raise ValueError(
                f"Shape mismatch for {key}: got {tuple(incoming.shape)}, "
                f"expected {tuple(current.shape)}."
            )
        new_state[key] = incoming.to(dtype=current.dtype)

    model.load_state_dict(new_state, strict=True)


def train_local(
    model: nn.Module,
    train_loader: DataLoader,
    config: Optional[TrainingConfig] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    criterion: Optional[Callable] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Convenience wrapper returning the locally updated model and metrics."""
    trainer = LocalTrainer(model, config, optimizer, criterion)
    return model, trainer.fit(train_loader)


__all__ = [
    "TrainingConfig",
    "LocalTrainer",
    "train_local",
    "get_model_parameters",
    "set_model_parameters",
]
