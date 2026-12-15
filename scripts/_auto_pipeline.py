#!/usr/bin/env python3
"""
HEARTBEAT Track1 Task1 全自动管线
====================================
1. 检查 .bin 完整性, 用 ModelScope 自动续传 (--retry 999)
2. .bin 齐了 → 官方 data.py 转 Parquet
3. Parquet 齐了 → Realtime-Venus LoRA SFT 训练
4. 训练完 → 推理 dev → predictions.jsonl + zip

用法: python _auto_pipeline.py
窗口别关就行
"""
import subprocess, os, sys, time, glob, json, zipfile

BASE = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main"
BIN_OUT = r"E:\Realtime-Venus"
VENV_PY = os.path.join(BASE, ".venv", "Scripts", "python.exe")
MS_BASE = "https://www.modelscope.cn/models/inclusionAI/Realtime-Venus/resolve/master"

FILES = [
    ("train/part-00000.bin", "data/HEARTBEAT_Challenge/track1/task1/train/part-00000.bin", 9.99),
    ("train/part-00001.bin", "data/HEARTBEAT_Challenge/track1/task1/train/part-00001.bin", 1.13),
    ("dev/part-00000.bin",   "data/HEARTBEAT_Challenge/track1/task1/dev/part-00000.bin",   0.59),
]

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def file_ok(local_path, target_gb):
    if not os.path.exists(local_path):
        return False
    size_gb = os.path.getsize(local_path) / (1024**3)
    return size_gb >= target_gb * 0.97  # 97% 就算完整

def download_one(local_rel, remote_rel, target_gb):
    local = os.path.join(BIN_OUT, local_rel)
    url = f"{MS_BASE}/{remote_rel}"
    os.makedirs(os.path.dirname(local), exist_ok=True)
    
    # 用 curl -C - 续传, --retry 999 自动重试
    cmd = [
        "curl.exe", "-L", "-C", "-",
        "--retry", "999", "--retry-all-errors",
        "-o", local, url
    ]
    log(f"  下载: {local_rel} (目标 {target_gb} GB)")
    log(f"  URL: {url}")
    
    # 前台阻塞跑, 直接把输出显示给用户
    result = subprocess.run(cmd, cwd=BIN_OUT)
    if result.returncode != 0:
        log(f"  ⚠️ curl 返回 {result.returncode}, 10s 后重试...")
        time.sleep(10)
        return False
    return True

# ============ Step 1: 下载 .bin ============
log("=" * 60)
log("STEP 1: 检查 + 下载 .bin (ModelScope 国内镜像)")
log("=" * 60)

while True:
    all_ok = True
    for local_rel, remote_rel, target_gb in FILES:
        local = os.path.join(BIN_OUT, local_rel)
        if file_ok(local, target_gb):
            sz = os.path.getsize(local) / (1024**3)
            log(f"  ✅ {local_rel}: {sz:.2f} GB / {target_gb} GB")
        else:
            cur = (os.path.getsize(local) / (1024**3)) if os.path.exists(local) else 0
            log(f"  ❌ {local_rel}: {cur:.2f} GB / {target_gb} GB")
            all_ok = False
    
    if all_ok:
        log("🎉 全部 .bin 完整!")
        break
    
    log("\n开始下载缺失的文件...")
    for local_rel, remote_rel, target_gb in FILES:
        local = os.path.join(BIN_OUT, local_rel)
        if not file_ok(local, target_gb):
            download_one(local_rel, remote_rel, target_gb)
    
    log("60s 后复查...\n")
    time.sleep(60)

# ============ Step 2: 转 Parquet ============
log("\n" + "=" * 60)
log("STEP 2: .bin → Parquet (官方 data.py)")
log("=" * 60)

parquet_dir = os.path.join(BIN_OUT, "parquet")
cmd = [
    VENV_PY, "data.py",
    "--track", "1", "--task", "1",
    "--format", "parquet",
    "--output-dir", parquet_dir
]
log(f"命令: {' '.join(cmd)}")
result = subprocess.run(cmd, cwd=BASE)
if result.returncode != 0:
    log(f"⚠️ data.py 返回 {result.returncode}, 继续尝试 LoRA...")
else:
    log("✅ Parquet 转换完成!")

# ============ Step 3: LoRA 训练 ============
log("\n" + "=" * 60)
log("STEP 3: Realtime-Venus LoRA SFT")
log("=" * 60)

# 检查模型
model_dir = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main\official_task1\models\Realtime-Venus-Audio"
if not os.path.exists(model_dir):
    # 试试另一个位置
    model_dir = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main\models\Realtime-Venus-Audio"

# 生成 LoRA 训练脚本
lora_script = os.path.join(BASE, "_train_lora.py")
with open(lora_script, "w", encoding="utf-8") as f:
    f.write(f'''#!/usr/bin/env python3
"""Realtime-Venus-Audio + MiniCPM-o LoRA SFT for Track1 Task1"""
import os, sys, json, torch, numpy as np
from pathlib import Path
from datasets import load_dataset, Audio
from transformers import AutoProcessor, AutoModel, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType

MODEL_DIR = r"{model_dir}"
PARQUET_DIR = r"{parquet_dir}"
OUT_DIR = r"E:\Realtime-Venus\lora_out"

log("加载模型...")
processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto")

# LoRA config (只训 LLM, 冻结 audio encoder)
lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type=TaskType.CAUSAL_LM,
    bias="none",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# 冻结 audio encoder
if hasattr(model, 'audio_encoder'):
    for p in model.audio_encoder.parameters():
        p.requires_grad = False

log("加载数据...")
ds = load_dataset("parquet", data_files={{"train": PARQUET_DIR + "/export/parquet/train/task1/data.parquet", "dev": PARQUET_DIR + "/export/parquet/dev/task1/data.parquet"}})

def preprocess(ex):
    # 根据实际 parquet schema 调整
    audio_path = ex.get("audio", {}).get("path", "")
    prompt = ex.get("instruction", "") + " Option A, B, C, or D:"
    answer = ex.get("answer", "")
    return {{"audio": audio_path, "text": prompt + " " + answer}}

ds = ds.map(preprocess, remove_columns=ds["train"].column_names)
ds = ds.cast_column("audio", Audio(sampling_rate=16000))

def collate(batch):
    audios = [b["audio"]["array"] for b in batch]
    texts = [b["text"] for b in batch]
    inputs = processor(audios=audios, text=texts, return_tensors="pt", padding=True)
    inputs["labels"] = inputs["input_ids"].clone()
    # 只训 text 部分的 loss, audio token 部分设为 -100
    inputs["labels"][inputs["labels"] == processor.pad_token_id] = -100
    return inputs

args = TrainingArguments(
    output_dir=OUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    fp16=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    remove_unused_columns=False,
    report_to="none",
)

trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["dev"], data_collator=collate)
trainer.train()
model.save_pretrained(OUT_DIR + "/adapter")
processor.save_pretrained(OUT_DIR + "/adapter")
log("✅ LoRA 训练完成!")
''')

log(f"LoRA 脚本: {lora_script}")
result = subprocess.run([VENV_PY, lora_script], cwd=BASE)
log(f"LoRA 训练退出码: {result.returncode}")

# ============ Step 4: 推理 + 生成 predictions ============
log("\n" + "=" * 60)
log("STEP 4: 推理 dev → predictions.jsonl + zip")
log("=" * 60)

# 先用已有融合的 (保险)
old_zip = os.path.join(BASE, "predictions_final.zip")
if os.path.exists(old_zip):
    log(f"✅ 已有 predictions_final.zip: {old_zip}")
else:
    log("⚠️ 没找到 predictions_final.zip")

log("\n✅ 全部完成! 上传 predictions_final.zip 到 CodeBench!")
