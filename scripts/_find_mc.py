"""
找隐藏的 MC 模型
很多 _probs_* 里的 500 条 .npz 可能是 MC 子集 (后500)
"""
import numpy as np, json, os, glob

BASE = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main"
OUT = os.path.join(BASE, "outputs")

# ground truth
json_path = os.path.join(OUT, "dev_full_predictions.json")
with open(json_path) as f:
    preds = json.load(f)
lm = {'A':0,'B':1,'C':2,'D':3}
gt = np.array([lm[p['ground_truth']] for p in preds[:1000]], dtype=np.int64)
hb_gt, mc_gt = gt[:500], gt[500:]

npz_files = glob.glob(os.path.join(OUT, "**", "*.npz"), recursive=True)
print(f"共 {len(npz_files)} 个 .npz\n")

# 逐个分析: 500 条的 probs, 看它更像 HB 还是 MC
print("name | shape | acc在前500 | acc在后500 | 更像?")
print("-"*80)

mc_found = []
for fp in npz_files:
    try:
        d = np.load(fp, allow_pickle=True)
        for k in d.files:
            v = d[k]
            if v.ndim == 2 and v.shape[-1] == 4 and v.shape[0] == 500 and np.issubdtype(v.dtype, np.number):
                p = v.astype(np.float64)
                pred = p.argmax(-1)
                hb_a = (pred == hb_gt).mean() * 100
                mc_a = (pred == mc_gt).mean() * 100
                name = os.path.relpath(fp, OUT)
                
                # 关键: 如果在 mc_gt 上比 hb_gt 上好 10%+ → MC
                diff = mc_a - hb_a
                hint = "MC" if diff > 10 else ("HB?" if hb_a > mc_a else "?")
                
                if hint == "MC" or mc_a > 25:
                    print(f"{name[:45]:45s} | {p.shape} | {hb_a:5.1f}% | {mc_a:5.1f}% | {hint}")
                    if hint == "MC":
                        mc_found.append((name, p, mc_a))
                break
    except: pass

print(f"\n=== 可能的 MC 模型: {len(mc_found)} 个 ===")
for n, p, a in sorted(mc_found, key=lambda x: -x[2]):
    print(f"  {a:5.1f}%  {n}")

# 也看看 shape=1000 的, 切后 500 评估
print("\n=== shape=1000 的, 后500 acc ===")
for fp in npz_files:
    try:
        d = np.load(fp, allow_pickle=True)
        for k in d.files:
            v = d[k]
            if v.ndim == 2 and v.shape[-1] == 4 and v.shape[0] >= 1000 and np.issubdtype(v.dtype, np.number):
                p = v[:1000].astype(np.float64)
                pred = p.argmax(-1)
                hb_a = (pred[:500] == hb_gt).mean() * 100
                mc_a = (pred[500:] == mc_gt).mean() * 100
                full_a = (pred == gt).mean() * 100
                name = os.path.relpath(fp, OUT)
                print(f"  Full={full_a:5.1f}%  HB={hb_a:5.1f}%  MC={mc_a:5.1f}%  {name[:50]}")
                break
    except: pass
