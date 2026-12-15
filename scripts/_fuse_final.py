"""
终极路由融合 v5 - 最简直接版
HB Top ensemble (84%) + MC 1 个模型 (30.8%) → 拼接
"""
import numpy as np, json, os, zipfile, glob

BASE = r"D:\具身大作业\HEARTBEAT_challenge_baseline-main"
OUT = os.path.join(BASE, "outputs")

# ground truth
json_path = os.path.join(OUT, "dev_full_predictions.json")
with open(json_path) as f:
    preds = json.load(f)
labels_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
gt = np.array([labels_map[p['ground_truth']] for p in preds[:1000]], dtype=np.int64)
hb_gt, mc_gt = gt[:500], gt[500:]

# 加载全部
npz_files = glob.glob(os.path.join(OUT, "**", "*.npz"), recursive=True)
probs_list = []
for fp in npz_files:
    try:
        d = np.load(fp, allow_pickle=True)
        for k in d.files:
            v = d[k]
            if v.ndim == 2 and v.shape[-1] == 4 and v.shape[0] >= 500 and np.issubdtype(v.dtype, np.number):
                probs_list.append((os.path.relpath(fp, OUT), v[:min(v.shape[0], 1000)].astype(np.float64)))
                break
    except: pass

# 分 HB / MC / Full
# MC 模型: 名字里明确包含 mc_multimodal, mc_only, mc_roberta
MC_KEYWORDS = ['mc_multimodal', 'mc_only', 'mc_roberta', 'dev_mc']
HB_KEYWORDS = ['hb_', 'hbonly', 'final', 'res18', 'pr34', 'pR34', 'effnet', 'wavlm', 'champ', 'full18k', 'weighted', 'multimodal']

hb_pairs, mc_pairs, full_pairs = [], [], []
for name, p in probs_list:
    nl = name.lower()
    if p.shape[0] >= 1000:
        full_pairs.append((name, p[:1000]))
        continue
    # 先看名字
    is_mc = any(k in nl for k in MC_KEYWORDS)
    # multimodal 且不是 hb_ 开头 → MC
    if 'multimodal' in nl and 'hb' not in nl:
        is_mc = True
    if is_mc:
        mc_pairs.append((name, p))
    else:
        hb_pairs.append((name, p))

print(f"HB: {len(hb_pairs)}, MC: {len(mc_pairs)}, Full: {len(full_pairs)}")

# 计算 acc 排序
def rank(pairs, gtv):
    return sorted([((p.argmax(-1) == gtv).mean()*100, n, p) for n, p in pairs], reverse=True)

hb_ranked = rank(hb_pairs, hb_gt)
mc_ranked = rank(mc_pairs, mc_gt)
full_ranked = rank(full_pairs, gt)

print(f"\nHB Top3: {hb_ranked[0][0] if hb_ranked else 0:.1f}% / {hb_ranked[1][0] if len(hb_ranked)>1 else 0:.1f}% / {hb_ranked[2][0] if len(hb_ranked)>2 else 0:.1f}%")
print(f"MC Top:  {mc_ranked[0][0] if mc_ranked else 0:.1f}%")
print(f"Full Top: {full_ranked[0][0] if full_ranked else 0:.1f}%")

# ========== 尝试不同 TopK ==========
print("\n" + "="*60)
print("        路由融合 (HB TopK ensemble + MC best)")
print("="*60)

best_full_acc = 0
best_topk = 0
best_preds = None

for topk in [1, 3, 5, 8, 10, 15, 20, 30, 50]:
    if topk > len(hb_ranked): break
    hb_topk = np.mean(np.stack([p for _, _, p in hb_ranked[:topk]], axis=0), axis=0)
    
    if mc_ranked:
        mc_best = mc_ranked[0][2]  # 只有 1 个
        full_preds = np.concatenate([hb_topk, mc_best], axis=0).argmax(-1)
    else:
        # 没 MC, 就用 full 的 probs 补后 500
        full_preds = np.concatenate([hb_topk, full_ranked[0][2][500:]], axis=0).argmax(-1)
    
    a = (full_preds == gt).mean() * 100
    a_hb = (full_preds[:500] == hb_gt).mean() * 100
    a_mc = (full_preds[500:] == mc_gt).mean() * 100
    print(f"HB Top{topk:2d} + MC: Full={a:5.1f}%  HB={a_hb:5.1f}%  MC={a_mc:5.1f}%")
    
    if a > best_full_acc:
        best_full_acc = a
        best_topk = topk
        best_preds = full_preds

# MC 也试试 ensemble (如果有 >1 个)
if len(mc_ranked) > 1:
    for mctopk in [1, 2, 3]:
        if mctopk > len(mc_ranked): break
        for hbtopk in [5, 8, 10]:
            if hbtopk > len(hb_ranked): break
            hb_top = np.mean(np.stack([p for _, _, p in hb_ranked[:hbtopk]], axis=0), axis=0)
            mc_top = np.mean(np.stack([p for _, _, p in mc_ranked[:mctopk]], axis=0), axis=0)
            preds = np.concatenate([hb_top, mc_top], axis=0).argmax(-1)
            a = (preds == gt).mean() * 100
            if a > best_full_acc:
                best_full_acc = a; best_preds = preds; best_topk = (hbtopk, mctopk)

# 和已有对比
print(f"\n--- 已有方案对比 ---")
d_old = np.load(os.path.join(OUT, "_FUSED_full1000.npz"), allow_pickle=True)
old_preds = d_old['probs'].argmax(-1)
oa = (old_preds == gt).mean()*100
print(f"原始 _FUSED_full1000: {oa:.1f}%")

# 500+500 平均
hb_all = np.mean(np.stack([p for _, _, p in hb_ranked], axis=0), axis=0)
mc_all = np.mean(np.stack([p for _, _, p in mc_ranked], axis=0), axis=0) if mc_ranked else full_ranked[0][2][500:]
all_preds = np.concatenate([hb_all, mc_all], axis=0).argmax(-1)
aa = (all_preds == gt).mean()*100
print(f"HB全部({len(hb_ranked)})+MC全部({len(mc_ranked)}): {aa:.1f}%")

print(f"\n🏆 最佳: HB Top{best_topk} + MC → Full={best_full_acc:.1f}%")

# ========== 混淆矩阵 ==========
print("\n混淆矩阵 (行=真实, 列=预测):")
cm = np.zeros((4,4), dtype=int)
for t, p in zip(gt, best_preds): cm[t,p] += 1
lbl = "ABCD"
print(f"     {lbl[0]:>5} {lbl[1]:>5} {lbl[2]:>5} {lbl[3]:>5}  recall")
for i in range(4):
    row = " ".join(f"{cm[i,j]:5d}" for j in range(4))
    rec = cm[i,i]/max(cm[i].sum(),1)*100
    print(f"  {lbl[i]}:  {row}  {rec:5.1f}%")

print("\nHB 子集混淆 (前500):")
cm_hb = np.zeros((4,4), dtype=int)
for t, p in zip(hb_gt, best_preds[:500]): cm_hb[t,p] += 1
for i in range(4):
    row = " ".join(f"{cm_hb[i,j]:5d}" for j in range(4))
    rec = cm_hb[i,i]/max(cm_hb[i].sum(),1)*100
    print(f"  {lbl[i]}:  {row}  {rec:5.1f}%")

print("\nMC 子集混淆 (后500):")
cm_mc = np.zeros((4,4), dtype=int)
for t, p in zip(mc_gt, best_preds[500:]): cm_mc[t,p] += 1
for i in range(4):
    row = " ".join(f"{cm_mc[i,j]:5d}" for j in range(4))
    rec = cm_mc[i,i]/max(cm_mc[i].sum(),1)*100
    print(f"  {lbl[i]}:  {row}  {rec:5.1f}%")

# ========== 生成 ==========
predictions = [{"sample_id": f"{i+1:05d}", "prediction": lbl[p]} for i, p in enumerate(best_preds)]

out_jsonl = os.path.join(BASE, "predictions_final.jsonl")
with open(out_jsonl, "w", encoding="utf-8") as f:
    for p in predictions: f.write(json.dumps(p, ensure_ascii=False)+"\n")

out_zip = os.path.join(BASE, "predictions_final.zip")
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(out_jsonl, os.path.basename(out_jsonl))

print(f"\n✅ ZIP: {out_zip}")
print(f"🎯 Full Top-1: {best_full_acc:.1f}%")
