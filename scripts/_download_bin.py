"""下载 Track1 Task1 .bin 训练/验证数据 (11.7 GB)"""
import os, time, requests

OUT = r"E:\Realtime-Venus"
os.makedirs(OUT, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://huggingface.co/inclusionAI/Realtime-Venus/resolve/main"

FILES = [
    ("data/HEARTBEAT_Challenge/track1/task1/train/part-00000.bin", "train/part-00000.bin"),
    ("data/HEARTBEAT_Challenge/track1/task1/train/part-00001.bin", "train/part-00001.bin"),
    ("data/HEARTBEAT_Challenge/track1/task1/dev/part-00000.bin",   "dev/part-00000.bin"),
]

def dl(remote, local):
    url = f"{BASE}/{remote}"
    final = os.path.join(OUT, local)
    os.makedirs(os.path.dirname(final), exist_ok=True)
    tmp = final + ".part"
    
    # 查目标大小
    try:
        r = requests.head(url, headers=UA, timeout=30, allow_redirects=True)
        target = int(r.headers.get("Content-Length", 0))
    except:
        target = 10_000_000_000
    
    exist = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    final_size = os.path.getsize(final) if os.path.exists(final) else 0
    
    if final_size >= target > 0:
        print(f"  ✅ {os.path.basename(local)} 已完整 ({final_size/1e9:.2f} GB)")
        return True
    
    print(f"  {os.path.basename(local)}: {exist/1e9:.2f}/{target/1e9:.2f} GB")
    
    headers = dict(UA)
    if exist > 0:
        headers["Range"] = f"bytes={exist}-"
    
    t0 = time.time()
    last_print = exist
    
    while True:
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=600, allow_redirects=True)
            if r.status_code == 416:
                break
            mode = "ab" if (exist > 0 and r.status_code == 206) else "wb"
            if exist > 0 and r.status_code == 200:
                exist = 0
                mode = "wb"
                headers = dict(UA)
            
            with open(tmp, mode) as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
                        exist += len(chunk)
                        if exist - last_print >= 500 * 1024 * 1024:
                            dt = time.time() - t0
                            mbps = (exist - last_print) / max(dt, 0.01) / 1e6
                            eta = (target - exist) / max(mbps * 1e6, 1) / 60
                            print(f"      {exist/1e9:.2f}/{target/1e9:.2f} GB  @ {mbps:.1f} MB/s  ETA {eta:.0f} min")
                            last_print = exist
                            t0 = time.time()
            break
        except Exception as e:
            print(f"    重试: {e}")
            time.sleep(5)
            exist = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            headers = dict(UA)
            if exist > 0:
                headers["Range"] = f"bytes={exist}-"
    
    if os.path.exists(final):
        os.remove(final)
    if os.path.exists(tmp):
        os.rename(tmp, final)
    print(f"  ✅ {os.path.basename(local)}: {os.path.getsize(final)/1e9:.2f} GB  用时 {(time.time()-t0)/60:.1f} min")
    return True

print(f"Track1 Task1 .bin 数据下载 → {OUT}")
print(f"总计约 11.7 GB\n")

for remote, local in FILES:
    dl(remote, local)

print(f"\n=== 下载完成 ===")
total = sum(os.path.getsize(os.path.join(OUT, local)) for _, local in FILES if os.path.exists(os.path.join(OUT, local)))
print(f"  总大小: {total/1e9:.2f} GB")
print(f"  下一步: 官方 data.py → Parquet → LoRA 训练")
