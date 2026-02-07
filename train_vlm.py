"""
VLM 图像→报告训练：仅训练 Vision+Bridge，Mamba 冻结。
输入：问题+报告；Loss 只对「报告」部分计算，与推理时「问题+换行」后生成报告一致。

用法:
  python train_vlm.py --epochs 20 --batch_size 1 --lr 2e-5 --max_visual_tokens 96
  python train_vlm.py --epochs 20 --batch_size 1 --lr 2e-5 --max_visual_tokens 64 --gradient_accumulation_steps 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import os
import torch
# RTX 5090 (sm_120)：默认强制 reference 实现，避免 no kernel image。若已用 PTX 重新编译 causal-conv1d/mamba-ssm，可设 MAMBA_FORCE_CUDA=1 走 Fast Path。
_force_cuda = os.environ.get("MAMBA_FORCE_CUDA", "0") == "1"
if not _force_cuda:
    try:
        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            if cap >= (12, 0):
                import mamba_ssm.ops.selective_scan_interface as _ssi
                _ref_fn = _ssi.selective_scan_ref
                _ssi.selective_scan_fn = _ref_fn
                import mamba_ssm.modules.mamba_simple as _mamba_simple
                _mamba_simple.selective_scan_fn = _ref_fn
                _mamba_simple.causal_conv1d_fn = None
                _mamba_simple.causal_conv1d_update = None
                print("RTX 5090 (sm_120): bridge 使用 mamba_ssm reference 实现（无兼容 CUDA 内核），训练可正常进行。", flush=True)
    except Exception:
        pass
else:
    print("MAMBA_FORCE_CUDA=1: 强制使用 CUDA Fast Path（请确保已用 PTX 重新编译 causal-conv1d 与 mamba-ssm）。", flush=True)

import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from data.medical_vlm_dataset import MedicalVLMDataset, load_paths_config
from model.forward_medical_vlm import build_medical_vlm_from_config
from inference import _pool_visual_tokens

# 默认文本长度；医学报告较长，过小会截断。OOM 时可传 --max_text_len 256
DEFAULT_MAX_TEXT_LEN = 512


def compute_batch_loss(
    batch: dict,
    vision_bridge: torch.nn.Module,
    llm_model: torch.nn.Module,
    embed: torch.nn.Module,
    tokenizer,
    device: torch.device,
    llm_device: torch.device,
    max_visual_tokens: int,
    max_text_len: int,
    d_model: int,
    use_gradient_checkpointing: bool = False,
) -> torch.Tensor:
    """
    单 batch 前向 + caption loss。
    Loss 仅对「回答」部分计算（视觉+问题+换行 均为 -100）。
    """
    images = batch["image"].to(device)
    if images.dim() == 3:
        images = images.unsqueeze(1)
    questions = batch["question"]
    answers = batch["answer"]
    B = images.shape[0]

    # 视觉编码 + 池化（可选梯度检查点省显存）
    if use_gradient_checkpointing and vision_bridge.training:
        vis = torch.utils.checkpoint.checkpoint(vision_bridge, images, use_reentrant=False)
    else:
        vis = vision_bridge(images)
    vis = _pool_visual_tokens(vis, max_visual_tokens)
    L_vis = vis.shape[1]

    # 文本：与推理一致格式为 "问题\n回答"
    full_texts = [f"{q}\n{a}" for q, a in zip(questions, answers)]
    enc = tokenizer(
        full_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_text_len,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # 仅对「回答」算 loss；prompt 长度 = "问题\n" 的 token 数（与推理一致）
    q_texts = [f"{q}\n" for q in questions]
    q_enc = tokenizer(
        q_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_text_len,
    )
    q_lens = q_enc["attention_mask"].sum(dim=1).tolist()

    # Embedding（LLM 嵌入维须与 bridge_d_model 一致，否则需投影或 pad/trim）
    text_emb = embed(input_ids.to(llm_device))
    E = text_emb.shape[-1]
    if E != d_model:
        if E < d_model:
            pad = torch.zeros(B, text_emb.shape[1], d_model - E, device=text_emb.device, dtype=text_emb.dtype)
            text_emb = torch.cat([text_emb, pad], dim=-1)
        else:
            text_emb = text_emb[:, :, :d_model]
    vis = vis.to(llm_device)

    # 可选 CMI
    cmi = getattr(vision_bridge, "cmi_connector", None)
    if cmi is not None:
        prompt_len = int(max(q_lens)) if q_lens else 0
        prompt_embeds = text_emb[:, :prompt_len, :]
        vis = cmi(vis, prompt_embeds)
        L_vis = vis.shape[1]

    inputs_embeds = torch.cat([vis, text_emb], dim=1)
    seq_len = inputs_embeds.shape[1]
    attn_mask = torch.ones((B, seq_len), device=llm_device, dtype=torch.long)
    attn_mask[:, L_vis:] = attention_mask.to(llm_device)

    # Labels：仅回答部分有效，其余 -100
    labels = torch.full(
        (B, seq_len), -100, device=llm_device, dtype=torch.long
    )
    for i in range(B):
        valid_len = int(attention_mask[i].sum().item())
        q_len = int(q_lens[i])
        if q_len > valid_len:
            q_len = valid_len
        start = L_vis + q_len
        end = L_vis + valid_len
        if end > start:
            labels[i, start:end] = input_ids[i, q_len:valid_len].to(llm_device)

    # 前向 + loss（logits[t] 预测 position t+1）
    llm_model.eval()
    out = llm_model(inputs_embeds=inputs_embeds, attention_mask=attn_mask)
    logits = out.logits[:, : seq_len - 1]
    shift_labels = labels[:, 1:]
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )
    return loss


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: 仅训练 Vision+Bridge，Mamba 冻结")
    parser.add_argument("--epochs", type=int, default=30, help="医学报告逻辑复杂，可增至 40 减轻欠拟合")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率；若 loss 震荡或幻觉严重可试 1e-5")
    parser.add_argument("--max_visual_tokens", type=int, default=196, help="视觉 token 上限，至少 196/256 避免生成过短；省显存靠冻结编码器+梯度检查点")
    parser.add_argument("--max_text_len", type=int, default=DEFAULT_MAX_TEXT_LEN, help="问题+报告总 token 上限，OOM 可改 256")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步数，>1 时等效更大 batch 且显存更低")
    parser.add_argument("--save_every_steps", type=int, default=0, help="每 N 步额外存一次权重，0 表示仅每 epoch 结束存")
    parser.add_argument("--log_every_steps", type=int, default=1, help="每 N 步打印一次 loss，默认 1（每步打印）")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader 线程数，Windows 报错可改为 0")
    parser.add_argument("--vision_checkpoint", type=str, default=None)
    parser.add_argument("--from_scratch", action="store_true")
    parser.add_argument("--mamba_model", type=str, default="state-spaces/mamba-2.8b-hf")
    parser.add_argument("--llm_8bit", action="store_true", help="LLM 8-bit 加载（需 bitsandbytes），显存约减半、训练略慢")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true", help="启用梯度检查点，省显存、略降速")
    parser.add_argument("--csv", type=str, default=None, help="直接指定 caption CSV，有值时优先于 paths.yaml")
    args = parser.parse_args()

    out_dir = Path(args.output_dir or str(REPO / "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_paths_config(REPO / "config" / "paths.yaml")
    config.setdefault("encoder_output_stage", 4)
    config.setdefault("encoder_target_spatial", 28)
    config["bridge_d_model"] = 2560

    csv_train = args.csv or config.get("caption_csv_train")
    if not Path(csv_train).exists():
        print("训练 CSV 不存在:", csv_train)
        return 1

    train_ds = MedicalVLMDataset(csv_train, prompt_json_file=config.get("caption_prompt_json"))
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    nw = args.num_workers if use_cuda else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=use_cuda,
    )

    # Vision+Bridge
    vision_bridge = build_medical_vlm_from_config(config)
    ckpt = args.vision_checkpoint
    if not getattr(args, "from_scratch", False):
        if not ckpt or not Path(ckpt).exists():
            for name in ["vision_bridge_vlm_final.pt", "vision_bridge_best_val.pt", "vision_bridge_final.pt"]:
                p = out_dir / name
                if p.exists():
                    ckpt = str(p)
                    break
        if ckpt and Path(ckpt).exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
            sd = state.get("model_state_dict", state)
            vision_bridge.load_state_dict(sd, strict=False)
            step_info = f" (从 step {state.get('step', '?')} 续训)" if isinstance(state, dict) and state.get("step") else ""
            print(f"Loaded Vision+Bridge: {ckpt}{step_info}", flush=True)
            print("若此前 Stage 1 proxy loss 极低（视觉特征退化为近零），建议改用 --from_scratch 重新初始化 Bridge。", flush=True)
    else:
        print("Training from scratch (random init).", flush=True)
    vision_bridge = vision_bridge.to(device)
    # 冻结编码器，只训练 Bridge，大幅省显存
    if hasattr(vision_bridge, "encoder"):
        for p in vision_bridge.encoder.parameters():
            p.requires_grad = False
        print("已冻结 nnunet_encoder，仅训练 Bridge", flush=True)
    trainable = [p for p in vision_bridge.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scaler = GradScaler("cuda") if device.type == "cuda" else None

    # Mamba 冻结（--llm_8bit 可显著降低显存，需 pip install bitsandbytes）
    print("加载 Mamba（冻结）...", flush=True)
    from llm.mamba_loader import load_mamba_lm
    llm_model, tokenizer = load_mamba_lm(
        args.mamba_model,
        device_map="auto" if device.type == "cuda" else None,
        load_in_8bit=getattr(args, "llm_8bit", False),
    )
    if hasattr(llm_model, "backbone") and hasattr(llm_model.backbone, "embeddings") and hasattr(llm_model, "lm_head"):
        llm_model.lm_head.weight = llm_model.backbone.embeddings.weight
    llm_model.eval()
    if hasattr(llm_model, "gradient_checkpointing_enable"):
        llm_model.gradient_checkpointing_enable()
    if hasattr(llm_model, "config"):
        llm_model.config.use_cache = False
    for p in llm_model.parameters():
        p.requires_grad = False
    llm_device = next(llm_model.parameters()).device
    embed = llm_model.get_input_embeddings()
    d_model = llm_model.config.hidden_size
    max_visual_tokens = getattr(args, "max_visual_tokens", 196)
    max_text_len = getattr(args, "max_text_len", DEFAULT_MAX_TEXT_LEN)

    print(f"max_visual_tokens={max_visual_tokens}（推理时须一致）", flush=True)
    print(f"max_text_len={max_text_len}, gradient_accumulation_steps={args.gradient_accumulation_steps}", flush=True)
    if device.type == "cuda":
        try:
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
            print(f"当前 GPU 显存: 已分配 {alloc_gb:.2f} GB, 已预留 {reserved_gb:.2f} GB（Mamba+视觉+序列较长时 28~31 GB 属正常）", flush=True)
            print("若需降低显存: 使用 --max_visual_tokens 64 --max_text_len 256 或 --llm_8bit", flush=True)
        except Exception:
            pass

    stage2_config = {
        "max_visual_tokens": max_visual_tokens,
        "mamba_model": args.mamba_model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_text_len": max_text_len,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "from_scratch": getattr(args, "from_scratch", False),
    }
    (out_dir / "stage2_config.json").write_text(json.dumps(stage2_config, indent=2), encoding="utf-8")

    # 日志
    log_csv = out_dir / "stage2_train_log.csv"
    heartbeat_path = out_dir / "stage2_heartbeat.txt"
    try:
        log_fh = open(log_csv, "w", encoding="utf-8")
        log_fh.write("step,epoch,caption_loss\n")
        log_fh.flush()
    except OSError as e:
        log_fh = None
        print(f"警告: 无法写日志 {log_csv}: {e}", flush=True)

    use_amp = device.type == "cuda" and scaler is not None
    use_grad_ckpt = getattr(args, "gradient_checkpointing", False)
    if use_grad_ckpt:
        print("已启用 gradient_checkpointing（省显存）", flush=True)
    global_step = 0
    epoch_avgs = []
    first_batch_done = False
    accum_steps = max(1, args.gradient_accumulation_steps)

    # 首 batch 前：确认 Loss 只对「回答」部分计算（便于排查幻觉/背诵问题）
    try:
        one = next(iter(train_loader))
        q0 = (one["question"] if isinstance(one["question"], str) else one["question"][0])
        a0 = (one["answer"] if isinstance(one["answer"], str) else one["answer"][0])
        q_enc = tokenizer([q0 + "\n"], return_tensors="pt", truncation=True, max_length=max_text_len)
        a_enc = tokenizer([a0], return_tensors="pt", truncation=True, max_length=max_text_len)
        prompt_len = q_enc["input_ids"].shape[1]
        answer_len = a_enc["input_ids"].shape[1]
        print(f"[debug] 样本0: prompt(问题+换行) token 数={prompt_len}, answer token 数={answer_len}; Loss 仅对 answer 部分计算", flush=True)
        # 解码 answer 部分前 60 token，确认是报告内容而非问题（若出现问题文本则 label 掩码有误）
        answer_ids = a_enc["input_ids"][0]
        n_show = min(60, answer_ids.size(0) if hasattr(answer_ids, "size") else len(answer_ids))
        head_decode = tokenizer.decode(
            answer_ids[:n_show].tolist() if hasattr(answer_ids, "tolist") else list(answer_ids[:n_show]),
            skip_special_tokens=True,
        )
        print(f"[debug] 样本0 answer 部分前约60 token 解码: {head_decode[:200]}...", flush=True)
    except Exception as e:
        print(f"[debug] 首 batch 检查跳过: {e}", flush=True)

    for epoch in range(args.epochs):
        vision_bridge.train()
        if hasattr(vision_bridge, "encoder"):
            # Keep frozen encoder in eval to avoid BN/Dropout updates with batch_size=1
            vision_bridge.encoder.eval()
        epoch_losses = []
        optimizer.zero_grad(set_to_none=True)

        for batch in train_loader:
            # Heartbeat to show progress even when the first step is slow.
            try:
                heartbeat_path.write_text(
                    f"epoch={epoch+1} step={global_step+1} start\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
            if global_step % args.log_every_steps == 0:
                print(f"epoch {epoch+1} step {global_step+1} start", flush=True)
            if use_amp:
                with autocast("cuda", dtype=torch.float16):
                    loss = compute_batch_loss(
                        batch,
                        vision_bridge,
                        llm_model,
                        embed,
                        tokenizer,
                        device,
                        llm_device,
                        max_visual_tokens,
                        max_text_len,
                        d_model,
                        use_gradient_checkpointing=use_grad_ckpt,
                    )
                loss = loss / accum_steps
                scaler.scale(loss).backward()
            else:
                loss = compute_batch_loss(
                    batch,
                    vision_bridge,
                    llm_model,
                    embed,
                    tokenizer,
                    device,
                    llm_device,
                    max_visual_tokens,
                    max_text_len,
                    d_model,
                    use_gradient_checkpointing=use_grad_ckpt,
                )
                loss = loss / accum_steps
                loss.backward()

            loss_val = loss.item() * accum_steps
            if not first_batch_done:
                first_batch_done = True
                if loss_val < 0.1:
                    print(f"警告: 首步 loss={loss_val:.4f} 异常低，请检查 label 是否只对回答部分", flush=True)
                elif loss_val > 15.0:
                    print(f"提示: 首步 loss={loss_val:.4f} 较高属正常", flush=True)

            epoch_losses.append(loss_val)
            global_step += 1

            if global_step % accum_steps == 0:
                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if global_step % args.log_every_steps == 0:
                print(f"epoch {epoch+1} step {global_step} caption_loss {loss_val:.4f}", flush=True)
                if log_fh is not None:
                    try:
                        log_fh.write(f"{global_step},{epoch+1},{loss_val:.6f}\n")
                        log_fh.flush()
                    except OSError:
                        pass

            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0 and global_step > 0:
                ckpt_path = out_dir / f"vision_bridge_vlm_step{global_step}.pt"
                torch.save({"step": global_step, "model_state_dict": vision_bridge.state_dict()}, ckpt_path)
                print(f"  [step {global_step}] 已保存 {ckpt_path}", flush=True)

        # epoch 末尾若有未 step 的累积梯度，补一次
        if accum_steps > 1 and global_step % accum_steps != 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
        epoch_avgs.append(avg_loss)
        ckpt_path = out_dir / "vision_bridge_vlm_final.pt"
        torch.save({"step": global_step, "model_state_dict": vision_bridge.state_dict()}, ckpt_path)
        print(f"epoch {epoch+1} 结束, 平均 caption_loss {avg_loss:.4f}, 保存 {ckpt_path}", flush=True)

    if log_fh is not None:
        try:
            log_fh.close()
        except OSError:
            pass
    print("VLM 训练完成", flush=True)
    if epoch_avgs:
        recent = epoch_avgs[-5:] if len(epoch_avgs) >= 5 else epoch_avgs
        print(f"最近 epoch 平均 loss: {[f'{x:.4f}' for x in recent]}", flush=True)
        print(f"Loss 曲线: {log_csv}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
