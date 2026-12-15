#!/usr/bin/env python3
"""极简自动续传 - Python requests + ModelScope, 不调 curl"""
import requests, os, time, sys

OUT = r"E:\Realtime-Venus"
MS = "https://www.modelscope.cn/models/inclusionAI/Realtime-Venus/resolve/master"
FILES = [
    ("train/part-00000.bin", "data/HEARTBEAT_Challenge/track1/task1/train/part-00000.bin", 9.99),
    ("train/part-00001.bin", "data/HEARTBEAT_Challenge/track1/task1/train/part-00001.bin", 1.13),
    ("dev/part-00000.bin",   "data/HEARTBEAT_Challenge/track1/task1/dev/part-00000.bin",   0.59),
]

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def size_ok(p, target_gb):
    if not os.path.exists(p): return False
    return os.path.getsize(p) >= target_gb * 1024**3 * 0.97

def download(local_rel, remote_rel, target_gb):
    local = os.path.join(OUT, local_rel)
    url = f"{MS}/{remote_rel}"
    os.makedirs(os.path.dirname(local), exist_ok=True)
    
    exist = os.path.getsize(local) if os.path.exists(local) else 0
    
    headers = {}
    mode = "wb"
    if exist > 0:
        headers["Range"] = f"bytes={exist}-"
        mode = "ab"
    
    log(f"  {local_rel}: 已有 {exist/1024**3:.2f} GB, {'续传' if exist else '从头'}")
    
    try:
        r = requests.get(url, headers=headers, stream=True, timeout=30, 
                        verify=True, allow_redirects=True)
        
        if r.status_code == 206:
            # Range 请求成功
            pass
        elif r.status_code == 200 and exist > 0:
            # 服务器不支持 Range, 从头来
            log(f"  ⚠️ 服务器不支持断点, 从头下")
            exist = 0
            mode = "wb"
        elif r.status_code == 416:
            log(f"  ✅ 已完整!")
            return True
        else:
            log(f"  ⚠️ HTTP {r.status_code}")
            return False
        
        total = int(r.headers.get("Content-Length", target_gb * 1024**3))
        done = exist
        t0 = time.time()
        last_print = 0
        
        with open(local, mode) as f:
            for chunk in r.iter_content(chunk_size=8192*16):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last_print > 10:
                        elapsed = now - t0
                        speed = done / elapsed / 1024 / 1024 if elapsed > 0 else 0
                        pct = done / (exist + total) * 100 if (exist + total) > 0 else 0
                        log(f"    {done/1024**3:.2f} GB / ~{(exist+total)/1024**3:.2f} GB  {pct:.0f}%  {speed:.1f} MB/s")
                        last_print = now
        
        final = os.path.getsize(local) / 1024**3
        log(f"  ✅ {local_rel}: {final:.2f} GB")
        return True
        
    except Exception as e:
        log(f"  ⚠️ 错误: {e}, 10s 后重试...")
        time.sleep(10)
        return False

# 主循环
log("=" * 50)
log("自动续传启动 (ModelScope + Python requests)")
log("=" * 50)

while True:
    all_ok = True
    for local_rel, _, target_gb in FILES:
        local = os.path.join(OUT, local_rel)
        if size_ok(local, target_gb):
            sz = os.path.getsize(local) / 1024**3
            log(f"  ✅ {local_rel}: {sz:.2f} GB")
        else:
            cur = (os.path.getsize(local) / 1024**3) if os.path.exists(local) else 0
            log(f"  ❌ {local_rel}: {cur:.2f} / {target_gb} GB")
            all_ok = False
    
    if all_ok:
        log("🎉🎉🎉 全部完整!")
        break
    
    log("\n开始下载...")
    for local_rel, remote_rel, target_gb in FILES:
        local = os.path.join(OUT, local_rel)
        if not size_ok(local, target_gb):
            download(local_rel, remote_rel, target_gb)
    
    log("30s 后复查...\n")
    time.sleep(30)

log("\n✅ .bin 齐了! 下一步: data.py → Parquet → LoRA")
