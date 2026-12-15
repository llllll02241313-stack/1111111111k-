#!/usr/bin/env python3
"""测试 HF datasets 流式加载 (不下载完整 .bin)"""
import os, sys, time

# 测试 1: 官方 data.py 的 --sample-rows 参数 (HTTP Range)
print("=" * 50)
print("测试 1: 官方 data.py 用 HTTP Range 取 100 行")
print("=" * 50)

BASE = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main"
VENV = os.path.join(BASE, ".venv", "Scripts", "python.exe")

import subprocess
result = subprocess.run(
    [VENV, "data.py", "--track", "1", "--task", "1", 
     "--format", "parquet", "--sample-rows", "100",
     "--max-download-mib", "512",
     "--output-dir", r"E:\Realtime-Venus\parquet_test"],
    cwd=BASE, capture_output=True, text=True, timeout=300
)
print("STDOUT:", result.stdout[-2000:] if result.stdout else "(空)")
print("STDERR:", result.stderr[-2000:] if result.stderr else "(空)")
print("退出码:", result.returncode)

# 测试 2: datasets 库直接流式加载
print("\n" + "=" * 50)
print("测试 2: datasets 库流式加载 HF dataset")
print("=" * 50)
try:
    from datasets import load_dataset
    # HEARTBEAT Challenge 数据在 HF datasets hub
    ds = load_dataset(
        "inclusionAI/Realtime-Venus", 
        data_dir="data/HEARTBEAT_Challenge/track1/task1/train",
        split="train",
        streaming=True,
        trust_remote_code=True
    )
    print("✅ load_dataset 成功!")
    for i, ex in enumerate(ds):
        if i >= 3:
            break
        print(f"  样本 {i}: keys={list(ex.keys())}, audio_len={len(ex.get('audio',{}).get('array',[]))}")
    print("✅ 流式加载通了!")
except Exception as e:
    print(f"❌ load_dataset 失败: {e}")

print("\n完成!")
