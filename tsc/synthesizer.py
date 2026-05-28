import os
import time
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

try:
    from kornia import augmentation
except Exception:
    augmentation = None

import datafree
from datafree.hooks import DeepInversionHook
from datafree.utils import DataIter, ImagePool

from .consensus import TeacherSet, agreement_rate, compute_reliability, js_divergence, teacher_weights


class TeacherSetConsensusSynthesizer:
    """Generator-based DFKD synthesizer with Teacher-Set Consensus.

    It injects TSC in three places:
    1. consensus-guided generation,
    2. conflict-aware sample admission,
    3. reliability statistics for weighted distillation.
    """

    def __init__(
        self,
        teachers: TeacherSet,
        student: nn.Module,
        generator: nn.Module,
        nz: int,
        num_classes: int,
        img_size=(3, 32, 32),
        iterations: int = 100,
        lr_g: float = 1e-3,
        lr_z: float = 1e-3,
        synthesis_batch_size: int = 128,
        sample_batch_size: int = 128,
        oh: float = 1.0,
        bn: float = 1.0,
        adv: float = 0.0,
        con: float = 1.0,
        balance: float = 0.0,
        generation_weighting: str = "full",
        admit: str = "soft",
        keep_ratio: float = 0.75,
        reliability_conflict: float = 1.0,
        reliability_aug: float = 0.5,
        temperature: float = 1.0,
        bn_mmt: float = 0.0,
        save_dir: str = "run/tsc",
        transform=None,
        normalizer=None,
        device="cuda",
        workers: int = 4,
    ):
        self.teachers = teachers
        self.student = student
        self.generator = generator.to(device).train()
        self.nz = nz
        self.num_classes = num_classes
        self.img_size = img_size
        self.iterations = iterations
        self.lr_g = lr_g
        self.lr_z = lr_z
        self.synthesis_batch_size = synthesis_batch_size
        self.sample_batch_size = sample_batch_size
        self.oh = oh
        self.bn = bn
        self.adv = adv
        self.con = con
        self.balance = balance
        self.generation_weighting = generation_weighting
        self.admit = admit
        self.keep_ratio = keep_ratio
        self.reliability_conflict = reliability_conflict
        self.reliability_aug = reliability_aug
        self.temperature = temperature
        self.save_dir = save_dir
        self.transform = transform
        self.normalizer = normalizer
        self.device = torch.device(device)
        self.workers = workers
        self.data_pool = ImagePool(root=save_dir)
        self.data_iter = None
        self.last_stats: Dict[str, float] = {}
        self.hooks = [DeepInversionHook(m, bn_mmt) for m in self.teachers.bn_modules()]
        self.pool_transform = transforms.ToTensor()

        aug_ops = []
        if augmentation is not None:
            aug_ops.extend([
                augmentation.RandomCrop(size=[self.img_size[-2], self.img_size[-1]], padding=4),
                augmentation.RandomHorizontalFlip(),
            ])
        if normalizer is not None:
            aug_ops.append(normalizer)
        self.aug = transforms.Compose(aug_ops) if aug_ops else nn.Identity()

    def augment(self, images):
        return self.aug(images)

    def close(self) -> None:
        for hook in self.hooks:
            hook.remove()

    def _teacher_logits_and_prob(self, images):
        logits = self.teachers.logits(images)
        prob = torch.stack([F.softmax(logit / self.temperature, dim=1) for logit in logits], dim=0)
        return logits, prob

    def _generation_loss(self, images_aug, targets):
        logits, prob = self._teacher_logits_and_prob(images_aug)
        weights = teacher_weights(prob, tau=self.temperature, strategy=self.generation_weighting)
        ce = torch.stack([F.cross_entropy(logit, targets, reduction="none") for logit in logits], dim=0)
        loss_oh = (weights.detach() * ce).sum(dim=0).mean()
        loss_con = js_divergence(prob).mean()
        loss_bn = sum([hook.r_feature for hook in self.hooks]) if self.hooks else loss_oh.new_zeros(())

        ens = prob.mean(dim=0)
        avg_prob = ens.mean(dim=0).clamp_min(1e-8)
        loss_balance = (avg_prob * avg_prob.log()).sum()

        if self.adv > 0:
            student_logits = self.student(images_aug)
            ens_logits = torch.log(ens.clamp_min(1e-8))
            adv_loss = -F.kl_div(F.log_softmax(student_logits, dim=1), ens.detach(), reduction="batchmean")
            agree_mask = student_logits.argmax(1).eq(ens_logits.argmax(1)).float().mean()
            adv_loss = adv_loss * agree_mask.detach()
        else:
            adv_loss = loss_oh.new_zeros(())

        loss = self.oh * loss_oh + self.con * loss_con + self.bn * loss_bn + self.balance * loss_balance + self.adv * adv_loss
        return loss, {
            "loss_oh": float(loss_oh.detach().cpu()),
            "loss_con": float(loss_con.detach().cpu()),
            "loss_bn": float(loss_bn.detach().cpu()) if torch.is_tensor(loss_bn) else float(loss_bn),
            "loss_balance": float(loss_balance.detach().cpu()),
            "loss_adv": float(adv_loss.detach().cpu()),
            "agreement": float(agreement_rate(prob).mean().detach().cpu()),
            "conflict": float(js_divergence(prob).mean().detach().cpu()),
        }

    def _admit(self, images):
        images_aug = self.aug(images)
        with torch.no_grad():
            prob = self.teachers.probs(images_aug, temperature=self.temperature)
            images_aug2 = self.aug(images)
            aug_prob = self.teachers.probs(images_aug2, temperature=self.temperature)
            reliability = compute_reliability(
                prob,
                aug_prob=aug_prob,
                conflict_weight=self.reliability_conflict,
                aug_weight=self.reliability_aug,
            )
        if self.admit == "none":
            keep = torch.ones_like(reliability, dtype=torch.bool)
        elif self.admit == "topq":
            k = max(1, int(images.size(0) * self.keep_ratio))
            threshold = reliability.topk(k).values.min()
            keep = reliability >= threshold
        elif self.admit == "threshold":
            keep = reliability > 0
            if keep.sum() == 0:
                keep[reliability.argmax()] = True
        elif self.admit == "soft":
            keep = torch.ones_like(reliability, dtype=torch.bool)
        else:
            raise ValueError(f"Unknown admission mode: {self.admit}")
        return images[keep].detach(), reliability[keep].detach(), {
            "kept_ratio": float(keep.float().mean().cpu()),
            "reliability": float(reliability.mean().cpu()),
            "kept_reliability": float(reliability[keep].mean().cpu()),
        }

    def synthesize(self, targets: Optional[torch.Tensor] = None):
        start = time.time()
        self.student.eval()
        for teacher in self.teachers.teachers:
            teacher.eval()
        self.generator.train()

        z = torch.randn(self.synthesis_batch_size, self.nz, device=self.device).requires_grad_()
        if targets is None:
            targets = torch.randint(0, self.num_classes, (self.synthesis_batch_size,), device=self.device)
        else:
            targets = targets.to(self.device)

        optimizer = torch.optim.Adam(
            [{"params": self.generator.parameters()}, {"params": [z], "lr": self.lr_z}],
            lr=self.lr_g,
            betas=(0.5, 0.999),
        )

        best_inputs = None
        best_loss = float("inf")
        stats = {}
        for _ in range(self.iterations):
            inputs = self.generator(z)
            loss, stats = self._generation_loss(self.aug(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_inputs = inputs.detach()

        admitted, reliability, admit_stats = self._admit(best_inputs)
        self.data_pool.add(admitted)
        dataset = self.data_pool.get_dataset(transform=self.pool_transform)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.sample_batch_size,
            shuffle=True,
            num_workers=self.workers,
            pin_memory=torch.cuda.is_available(),
        )
        self.data_iter = DataIter(loader)
        self.student.train()

        self.last_stats = dict(stats)
        self.last_stats.update(admit_stats)
        self.last_stats["loss"] = best_loss
        self.last_stats["n_kept"] = int(admitted.size(0))
        return {"synthetic": best_inputs, "admitted": admitted}, time.time() - start

    def sample(self):
        if self.data_iter is None:
            raise RuntimeError("Call synthesize() before sample().")
        return self.data_iter.next()
