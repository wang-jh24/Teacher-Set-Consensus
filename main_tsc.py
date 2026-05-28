import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
FAST_DATAFREE = ROOT / "external" / "Fast-Datafree"
if not FAST_DATAFREE.exists():
    FAST_DATAFREE = ROOT.parent / "Fast-Datafree-main"
if str(FAST_DATAFREE) not in sys.path:
    sys.path.insert(0, str(FAST_DATAFREE))

import registry
import datafree
from tsc import TeacherSet, TeacherSetConsensusSynthesizer
from tsc.consensus import agreement_rate, compute_reliability, consensus_target, js_divergence, reliability_weighted_kd


def parse_args():
    parser = argparse.ArgumentParser(description="Teacher-Set Consensus for data-free knowledge distillation")

    parser.add_argument("--config", nargs="*", default=[], help="Optional JSON configs. Later configs and CLI values override earlier ones.")
    parser.add_argument("--data_root", default="./data")
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--teachers", nargs="+", default=["resnet34", "resnet50", "mobilenetv2"])
    parser.add_argument("--teacher_ckpts", nargs="+", default=[])
    parser.add_argument("--holdout_teacher", default="")
    parser.add_argument("--holdout_ckpt", default="")
    parser.add_argument("--student", default="resnet18")
    parser.add_argument("--resume", default="")
    parser.add_argument("--evaluate_only", action="store_true")

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--ep_steps", type=int, default=400)
    parser.add_argument("--kd_steps", type=int, default=400)
    parser.add_argument("--g_steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--synthesis_batch_size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lr_g", type=float, default=1e-3)
    parser.add_argument("--lr_z", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--T", type=float, default=1.0)

    parser.add_argument("--oh", type=float, default=1.0)
    parser.add_argument("--bn", type=float, default=1.0)
    parser.add_argument("--adv", type=float, default=0.0)
    parser.add_argument("--con", type=float, default=1.0)
    parser.add_argument("--balance", type=float, default=0.0)
    parser.add_argument("--bn_mmt", type=float, default=0.0)

    parser.add_argument("--admit", choices=["soft", "topq", "threshold", "none"], default="soft")
    parser.add_argument("--keep_ratio", type=float, default=0.75)
    parser.add_argument("--reliability_conflict", type=float, default=1.0)
    parser.add_argument("--reliability_aug", type=float, default=0.5)
    parser.add_argument("--reliability_kd", action="store_true")
    parser.add_argument("--disable_reliability_kd", action="store_true")
    parser.add_argument("--reliability_mode", choices=["minmax", "sigmoid", "raw"], default="minmax")
    parser.add_argument("--teacher_weight_tau", type=float, default=1.0)
    parser.add_argument("--teacher_weighting", choices=["full", "uniform", "confidence", "entropy", "agreement"], default="full")
    parser.add_argument("--generation_weighting", choices=["full", "uniform", "confidence", "entropy", "agreement"], default="full")
    parser.add_argument("--kd_alpha_ce", type=float, default=0.0)

    parser.add_argument("--nz", type=int, default=256)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument("--save_dir", default="checkpoints/tsc")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--print_freq", type=int, default=50)
    args = parser.parse_args()
    defaults = vars(parser.parse_args([]))
    if args.config:
        raw = vars(args)
        merged = dict(defaults)
        for cfg_path in args.config:
            with open(cfg_path, "r") as f:
                cfg = json.load(f)
            for key, value in cfg.items():
                if key not in merged:
                    raise ValueError("Unknown config key: %s" % key)
                merged[key] = value
        for key, value in raw.items():
            if key == "config":
                continue
            if value != defaults[key]:
                merged[key] = value
        args = argparse.Namespace(**merged)
    if args.disable_reliability_kd:
        args.reliability_kd = False
    if len(args.teacher_ckpts) == 0:
        raise ValueError("--teacher_ckpts must be provided by CLI or config.")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_state_dict(state_dict):
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    if "model" in state_dict:
        state_dict = state_dict["model"]
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    return cleaned


def load_checkpoint(model, path, strict=True):
    checkpoint = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(clean_state_dict(checkpoint), strict=strict)
    if missing or unexpected:
        print(f"[load] {path}: missing={len(missing)} unexpected={len(unexpected)}")
    return model


def prepare_model(model, device):
    model = model.to(device)
    if torch.cuda.device_count() > 1 and device.type == "cuda":
        model = nn.DataParallel(model)
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    top1 = 0.0
    top5 = 0.0
    loss_sum = 0.0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
        maxk = min(5, logits.size(1))
        _, pred = logits.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        top1 += correct[:1].reshape(-1).float().sum().item()
        top5 += correct[:maxk].reshape(-1).float().sum().item()
        total += targets.size(0)
    return {"acc1": 100.0 * top1 / total, "acc5": 100.0 * top5 / total, "loss": loss_sum / total}


@torch.no_grad()
def holdout_metrics(model, teacher_set, holdout_teacher, loader, args, device):
    if holdout_teacher is None:
        return {}
    model.eval()
    holdout_teacher.eval()
    total = 0
    conf_sum = 0.0
    agree_sum = 0.0
    entropy_sum = 0.0
    student_agree_sum = 0.0
    for images in loader:
        if isinstance(images, (list, tuple)):
            images = images[0]
        images = images.to(device, non_blocking=True)
        images_aug = model.augment(images)
        prob = teacher_set.probs(images_aug, temperature=args.T)
        ens = prob.mean(dim=0)
        h_prob = F.softmax(holdout_teacher(images_aug) / args.T, dim=1)
        h_conf, h_pred = h_prob.max(dim=1)
        ens_pred = ens.argmax(dim=1)
        student_pred = model.student(images_aug).argmax(dim=1)
        conf_sum += h_conf.sum().item()
        agree_sum += h_pred.eq(ens_pred).float().sum().item()
        student_agree_sum += h_pred.eq(student_pred).float().sum().item()
        entropy_sum += (-(h_prob.clamp_min(1e-8) * h_prob.clamp_min(1e-8).log()).sum(dim=1)).sum().item()
        total += images.size(0)
    if total == 0:
        return {}
    return {
        "holdout_conf": conf_sum / total,
        "holdout_agreement": agree_sum / total,
        "holdout_entropy": entropy_sum / total,
        "holdout_student_agreement": student_agree_sum / total,
    }


def train_kd(synthesizer, student, teacher_set, optimizer, args, device):
    student.train()
    total_loss = 0.0
    total_conflict = 0.0
    total_rel = 0.0
    for step in range(args.kd_steps):
        images = synthesizer.sample()
        if isinstance(images, (list, tuple)):
            images = images[0]
        images = images.to(device, non_blocking=True)
        images_aug = synthesizer.augment(images)
        images_aug2 = synthesizer.augment(images)

        with torch.no_grad():
            t_logits = teacher_set.logits(images_aug)
            _, target_prob, teacher_w = consensus_target(
                t_logits,
                temperature=args.T,
                weight_tau=args.teacher_weight_tau,
                strategy=args.teacher_weighting,
            )
            prob = torch.stack([F.softmax(logit / args.T, dim=1) for logit in t_logits], dim=0)
            aug_prob = teacher_set.probs(images_aug2, temperature=args.T)
            reliability = compute_reliability(
                prob,
                aug_prob=aug_prob,
                conflict_weight=args.reliability_conflict,
                aug_weight=args.reliability_aug,
            )

        s_logits = student(images_aug)
        loss = reliability_weighted_kd(
            s_logits,
            target_prob,
            reliability=reliability if args.reliability_kd else None,
            temperature=args.T,
            reliability_mode=args.reliability_mode,
        )
        if args.kd_alpha_ce > 0:
            hard = target_prob.argmax(dim=1)
            loss = loss + args.kd_alpha_ce * F.cross_entropy(s_logits, hard)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_conflict += float(js_divergence(prob).mean().detach().cpu())
        total_rel += float(reliability.mean().detach().cpu())

        if args.print_freq > 0 and (step + 1) % args.print_freq == 0:
            print(
                f"[KD] step={step + 1}/{args.kd_steps} "
                f"loss={total_loss / (step + 1):.4f} "
                f"conflict={total_conflict / (step + 1):.4f} "
                f"reliability={total_rel / (step + 1):.4f}"
            )
    return {
        "kd_loss": total_loss / max(1, args.kd_steps),
        "kd_conflict": total_conflict / max(1, args.kd_steps),
        "kd_reliability": total_rel / max(1, args.kd_steps),
    }


def save_checkpoint(state, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)


def main():
    args = parse_args()
    if len(args.teachers) != len(args.teacher_ckpts):
        raise ValueError("--teachers and --teacher_ckpts must have the same length.")
    if args.synthesis_batch_size is None:
        args.synthesis_batch_size = args.batch_size

    set_seed(args.seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(args.gpu)

    num_classes, ori_dataset, val_dataset = registry.get_dataset(args.dataset, data_root=args.data_root)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_cuda,
    )

    teachers = []
    for name, ckpt in zip(args.teachers, args.teacher_ckpts):
        teacher = registry.get_model(name, num_classes=num_classes)
        load_checkpoint(teacher, ckpt, strict=False)
        teacher = prepare_model(teacher, device).eval()
        teachers.append(teacher)
        print(f"[teacher] loaded {name} from {ckpt}")

    teacher_set = TeacherSet.from_iterable(teachers, device=device)
    holdout_teacher = None
    if args.holdout_teacher:
        if not args.holdout_ckpt:
            raise ValueError("--holdout_ckpt is required when --holdout_teacher is set.")
        holdout_teacher = registry.get_model(args.holdout_teacher, num_classes=num_classes)
        load_checkpoint(holdout_teacher, args.holdout_ckpt, strict=False)
        holdout_teacher = prepare_model(holdout_teacher, device).eval()
        for param in holdout_teacher.parameters():
            param.requires_grad_(False)
        print(f"[holdout] loaded {args.holdout_teacher} from {args.holdout_ckpt}")
    student = registry.get_model(args.student, num_classes=num_classes)
    if args.resume:
        load_checkpoint(student, args.resume, strict=False)
    student = prepare_model(student, device)

    generator = datafree.models.generator.Generator(nz=args.nz, ngf=args.ngf, img_size=args.img_size, nc=3)
    normalizer = datafree.utils.Normalizer(**registry.NORMALIZE_DICT[args.dataset])
    synthesizer = TeacherSetConsensusSynthesizer(
        teachers=teacher_set,
        student=student,
        generator=generator,
        nz=args.nz,
        num_classes=num_classes,
        img_size=(3, args.img_size, args.img_size),
        iterations=args.g_steps,
        lr_g=args.lr_g,
        lr_z=args.lr_z,
        synthesis_batch_size=args.synthesis_batch_size,
        sample_batch_size=args.batch_size,
        oh=args.oh,
        bn=args.bn,
        adv=args.adv,
        con=args.con,
        balance=args.balance,
        generation_weighting=args.generation_weighting,
        admit=args.admit,
        keep_ratio=args.keep_ratio,
        reliability_conflict=args.reliability_conflict,
        reliability_aug=args.reliability_aug,
        temperature=args.T,
        bn_mmt=args.bn_mmt,
        save_dir=os.path.join(args.save_dir, "synthetic"),
        transform=ori_dataset.transform,
        normalizer=normalizer,
        device=device,
        workers=args.workers,
    )

    optimizer = torch.optim.SGD(student.parameters(), args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=2e-4)

    if args.evaluate_only:
        metrics = evaluate(student, val_loader, device)
        print(f"[Eval] Acc@1={metrics['acc1']:.4f} Acc@5={metrics['acc5']:.4f} Loss={metrics['loss']:.4f}")
        return

    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    log_path = os.path.join(args.save_dir, "metrics.jsonl")

    best_acc1 = 0.0
    acc_max = 0.0
    start = time.time()
    for epoch in range(args.epochs):
        print(f"\n[Epoch {epoch + 1}/{args.epochs}]")
        loops = max(1, args.ep_steps // args.kd_steps)
        for loop in range(loops):
            _, gen_cost = synthesizer.synthesize()
            print(
                f"[TSC] loop={loop + 1}/{loops} cost={gen_cost:.1f}s "
                f"loss={synthesizer.last_stats.get('loss', 0):.4f} "
                f"conflict={synthesizer.last_stats.get('conflict', 0):.4f} "
                f"agreement={synthesizer.last_stats.get('agreement', 0):.4f} "
                f"kept={synthesizer.last_stats.get('kept_ratio', 0):.4f}"
            )
            if epoch >= args.warmup:
                kd_stats = train_kd(synthesizer, student, teacher_set, optimizer, args, device)
                print(
                    f"[KD] loss={kd_stats['kd_loss']:.4f} "
                    f"conflict={kd_stats['kd_conflict']:.4f} "
                    f"reliability={kd_stats['kd_reliability']:.4f}"
                )

        metrics = evaluate(student, val_loader, device)
        if synthesizer.data_iter is not None:
            sample_loader = synthesizer.data_iter.dataloader
            metrics.update(holdout_metrics(synthesizer, teacher_set, holdout_teacher, sample_loader, args, device))
        scheduler.step()
        acc_max = max(acc_max, metrics["acc1"])
        gap = abs(acc_max - metrics["acc1"])
        is_best = metrics["acc1"] > best_acc1
        best_acc1 = max(best_acc1, metrics["acc1"])
        print(
            f"[Eval] Acc@1={metrics['acc1']:.4f} Acc@5={metrics['acc5']:.4f} "
            f"Loss={metrics['loss']:.4f} Best={best_acc1:.4f} Gap={gap:.4f} "
            f"Lr={optimizer.param_groups[0]['lr']:.6f}"
        )
        if "holdout_conf" in metrics:
            print(
                f"[Holdout] conf={metrics['holdout_conf']:.4f} "
                f"agreement={metrics['holdout_agreement']:.4f} "
                f"entropy={metrics['holdout_entropy']:.4f} "
                f"student_agreement={metrics['holdout_student_agreement']:.4f}"
            )

        row = {
            "epoch": epoch + 1,
            "acc1": metrics["acc1"],
            "acc5": metrics["acc5"],
            "loss": metrics["loss"],
            "best_acc1": best_acc1,
            "acc_max": acc_max,
            "gap": gap,
            "lr": optimizer.param_groups[0]["lr"],
        }
        row.update({k: v for k, v in metrics.items() if k.startswith("holdout_")})
        row.update({"synth_" + k: v for k, v in synthesizer.last_stats.items() if isinstance(v, (int, float))})
        with open(log_path, "a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

        ckpt = {
            "epoch": epoch + 1,
            "student": args.student,
            "teachers": args.teachers,
            "state_dict": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc1": best_acc1,
            "acc_max": acc_max,
            "args": vars(args),
        }
        save_checkpoint(ckpt, os.path.join(args.save_dir, "last.pth"))
        if is_best:
            save_checkpoint(ckpt, os.path.join(args.save_dir, "best.pth"))

    synthesizer.close()
    print(f"[Done] best_acc1={best_acc1:.4f} elapsed={(time.time() - start) / 3600.0:.2f}h")


if __name__ == "__main__":
    main()
