from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)) else model


def entropy(prob: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    prob = prob.clamp_min(eps)
    return -(prob * prob.log()).sum(dim=-1)


def js_divergence(prob: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Multi-distribution Jensen-Shannon divergence.

    Args:
        prob: Tensor with shape [K, B, C], where K is teacher count.

    Returns:
        Tensor with shape [B].
    """
    prob = prob.clamp_min(eps)
    mean_prob = prob.mean(dim=0).clamp_min(eps)
    return (prob * (prob.log() - mean_prob.log().unsqueeze(0))).sum(dim=-1).mean(dim=0)


def agreement_rate(prob: torch.Tensor) -> torch.Tensor:
    """Fraction of teachers that agree with the ensemble top-1 label."""
    preds = prob.argmax(dim=-1)
    ens_pred = prob.mean(dim=0).argmax(dim=-1)
    return (preds == ens_pred.unsqueeze(0)).float().mean(dim=0)


def teacher_weights(prob: torch.Tensor, tau: float = 1.0, strategy: str = "full", eps: float = 1e-8) -> torch.Tensor:
    """Per-sample teacher weights from entropy and agreement to the ensemble."""
    ens = prob.mean(dim=0).clamp_min(eps)
    h = entropy(prob, eps=eps)
    deviation = (prob.clamp_min(eps) * (prob.clamp_min(eps).log() - ens.log().unsqueeze(0))).sum(dim=-1)
    if strategy == "uniform":
        return torch.ones(prob.size(0), prob.size(1), device=prob.device, dtype=prob.dtype) / float(prob.size(0))
    if strategy == "confidence":
        score = prob.max(dim=-1).values / max(tau, eps)
    elif strategy == "entropy":
        score = -h / max(tau, eps)
    elif strategy == "agreement":
        score = -deviation
    elif strategy == "full":
        score = -h / max(tau, eps) - deviation
    else:
        raise ValueError("Unknown teacher weighting strategy: %s" % strategy)
    return torch.softmax(score, dim=0)


def consensus_target(logits: Sequence[torch.Tensor], temperature: float = 1.0, weight_tau: float = 1.0, strategy: str = "full"):
    """Build p_tar(x)=sum_k w_k(x)p_k(x) from the teacher-set formula."""
    probs = torch.stack([F.softmax(logit / temperature, dim=1) for logit in logits], dim=0)
    weights = teacher_weights(probs, tau=weight_tau, strategy=strategy)
    target_prob = (weights.unsqueeze(-1) * probs).sum(dim=0)
    target_logit = torch.log(target_prob.clamp_min(1e-8))
    return target_logit, target_prob, weights


def ensemble_logits(logits: Sequence[torch.Tensor], tau: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return consensus_target(logits, temperature=tau, weight_tau=tau)


def compute_reliability(
    prob: torch.Tensor,
    aug_prob: Optional[torch.Tensor] = None,
    conflict_weight: float = 1.0,
    aug_weight: float = 0.5,
) -> torch.Tensor:
    ens = prob.mean(dim=0)
    confidence = ens.max(dim=1).values
    conflict = js_divergence(prob)
    if aug_prob is None:
        aug_instability = torch.zeros_like(confidence)
    else:
        aug_ens = aug_prob.mean(dim=0)
        label = ens.argmax(dim=1)
        p0 = ens.gather(1, label[:, None]).squeeze(1)
        p1 = aug_ens.gather(1, label[:, None]).squeeze(1)
        aug_instability = (p0 - p1).abs()
    return confidence - conflict_weight * conflict - aug_weight * aug_instability


def reliability_weighted_kd(
    student_logits: torch.Tensor,
    target_prob: torch.Tensor,
    reliability: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    reliability_mode: str = "minmax",
    reduction: str = "mean",
) -> torch.Tensor:
    log_prob_s = F.log_softmax(student_logits / temperature, dim=1)
    per_sample = F.kl_div(log_prob_s, target_prob.detach(), reduction="none").sum(dim=1) * (temperature * temperature)
    if reliability is not None:
        reliability = reliability.detach()
        if reliability_mode == "raw":
            weight = reliability.clamp_min(0.0)
        elif reliability_mode == "sigmoid":
            weight = torch.sigmoid(reliability)
        elif reliability_mode == "minmax":
            r_min, r_max = reliability.min(), reliability.max()
            weight = (reliability - r_min) / (r_max - r_min + 1e-8)
        else:
            raise ValueError("Unknown reliability_mode: %s" % reliability_mode)
        weight = weight / (weight.mean() + 1e-8)
        per_sample = per_sample * weight
    if reduction == "sum":
        return per_sample.sum()
    if reduction == "none":
        return per_sample
    return per_sample.mean()


class TeacherSet:
    def __init__(self, teachers, device):
        self.teachers = teachers
        self.device = device

    @classmethod
    def from_iterable(cls, teachers, device):
        device = torch.device(device)
        prepared = []
        for teacher in teachers:
            teacher = teacher.to(device).eval()
            for param in teacher.parameters():
                param.requires_grad_(False)
            prepared.append(teacher)
        if len(prepared) == 0:
            raise ValueError("TeacherSet needs at least one teacher.")
        return cls(prepared, device)

    def __len__(self) -> int:
        return len(self.teachers)

    def logits(self, images: torch.Tensor, normalized: bool = False) -> List[torch.Tensor]:
        return [teacher(images) for teacher in self.teachers]

    def probs(self, images: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        logits = self.logits(images)
        return torch.stack([F.softmax(logit / temperature, dim=1) for logit in logits], dim=0)

    def bn_modules(self) -> List[nn.BatchNorm2d]:
        modules: List[nn.BatchNorm2d] = []
        for teacher in self.teachers:
            modules.extend([m for m in _unwrap(teacher).modules() if isinstance(m, nn.BatchNorm2d)])
        return modules
