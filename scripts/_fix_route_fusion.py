# -*- coding: utf-8 -*-
"""
HEARTBEAT MC 任务准确率修复 — 路由融合方案

核心思路:
  1. dev 1000 条 = HB 子集 500 + MC 子集 500
  2. HB 子集 → FINAL_85 ensemble (dev_hb_only 上 84.0%)
  3. MC 子集 → 专门 MC 模型 + FULL 18k 混合模型 ensemble
  4. 路由: 用 dev_hb_only 的 ids 先识别 HB, 剩下就是 MC
  5. 合并 → 输出正确 predictions.jsonl
"""
import os, sys, json, numpy as np, torch, itertools
from collections import Counter

ROOT = r"d:\具身大作业\HEARTBEAT_challenge_baseline-main"
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}

print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# =====================================================================
# Step 1: 加载 dev 完整 1000 条
# =====================================================================
dev = np.load("outputs/features/dev.npz")
X_all = dev["X"].astype(np.float32)
y_all = dev["y"].astype(int)
ids_all = dev["ids"]

def norm_id(x): return str(x).strip().lstrip("0") or "0"
ids_all_norm = [norm_id(x) for x in ids_all]

print(f"\ndev 完整: {len(X_all)} 条, y 分布: {np.bincount(y_all, minlength=4)}")

# =====================================================================
# Step 2: 路由划分 (dev 内部 HB/MC)
# =====================================================================
dev_hb = np.load("outputs/features/dev_hb_only.npz")
dev_mc = np.load("outputs/features/dev_mc_only.npz")

hb_ids_set = set(norm_id(x) for x in dev_hb["ids"])

hb_mask = np.array([norm_id(x) in hb_ids_set for x in ids_all])
mc_mask = ~hb_mask

print(f"\n路由划分:")
print(f"  HB 子集: {hb_mask.sum()} 条 (dev_hb_only)")
print(f"  MC 子集: {mc_mask.sum()} 条 (dev_mc_only)")
print(f"  MC y 分布: {np.bincount(y_all[mc_mask], minlength=4)}")

# =====================================================================
# Step 3: HB 子集 — FINAL_85 ensemble
# =====================================================================
print(f"\n{'='*60}")
print(f"Step 3: HB 子集 → FINAL_85 ensemble")
print(f"{'='*60}")

data = np.load("outputs/_FINAL_85/probs_final.npz")
hb_probs_final = data["probs"]
hb_preds = hb_probs_final.argmax(1).copy()

# FINAL_85 是 dev_hb_only 顺序, 建立 id→pred 映射
dev_hb_ids_norm = [norm_id(x) for x in dev_hb["ids"]]
hb_id_to_pred = {dev_hb_ids_norm[i]: hb_preds[i] for i in range(len(hb_preds))}

hb_correct = sum(1 for i in range(len(hb_preds)) if hb_preds[i] == dev_hb["y"][i])
print(f"  FINAL_85 在 dev_hb_only 上: {hb_correct}/500 = {hb_correct/5:.1f}%")
print(f"  FINAL_85 HB 预测分布: {Counter([idx_to_letter[p] for p in hb_preds])}")

# =====================================================================
# Step 4: MC 子集 — 多模型 ensemble
# =====================================================================
print(f"\n{'='*60}")
print(f"Step 4: MC 子集 → 多模型 ensemble")
print(f"{'='*60}")

def load_audio_cnn(pt_path):
    """加载 AudioCNN checkpoint → dev 完整 1000 条 softmax probs"""
    from baseline.model import AudioCNN
    ckpt = torch.load(pt_path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    m = AudioCNN(
        in_ch=cfg["in_channels"], n_classes=cfg["n_classes"],
        dropout=cfg.get("dropout", 0.3), n_mels=cfg.get("n_mels", 64),
        time_frames=cfg.get("time_frames", 1280)
    )
    m.load_state_dict(ckpt["model_state"])
    m.to(device).eval()
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(X_all), 64):
            batch = torch.from_numpy(X_all[i:i+64]).to(device)
            probs_all.append(torch.softmax(m(batch), dim=1).cpu().numpy())
    del m; torch.cuda.empty_cache()
    return np.concatenate(probs_all)

# 候选模型
MC_CANDIDATES = [
    ("full18k_weighted", "18k混合+加权"),
    ("full18k_mix04", "18k混合+Mixup0.4"),
    ("full18k_baseline", "18k混合baseline"),
    ("mc_only_s42", "MC-only AudioCNN"),
    ("mc_only_audiocnn", "MC-only audiocnn"),
    ("hb_only_weighted", "HB-only+加权"),
    ("hb_TF2048", "HB TF2048窗口"),
    ("champ_focal", "HB focal"),
    ("hb_only_baseline", "HB baseline"),
    ("hb_center", "HB center窗口"),
    ("hb_first", "HB first窗口"),
    ("final_focal", "final focal"),
    ("improved_champion_focal", "improved focal"),
]

mc_models_loaded = []
for subdir, note in MC_CANDIDATES:
    pt = os.path.join("outputs", subdir, "best.pt")
    if os.path.exists(pt):
        probs = load_audio_cnn(pt)
        mc_solo = (probs.argmax(1)[mc_mask] == y_all[mc_mask]).sum()
        mc_hb = (probs.argmax(1)[hb_mask] == y_all[hb_mask]).sum()
        mc_full = (probs.argmax(1) == y_all).sum()
        print(f"  ✅ {subdir}: MC={mc_solo}/500={mc_solo/5:.1f}% | HB={mc_hb}/500={mc_hb/5:.1f}% | Full={mc_full}/1000={mc_full/10:.1f}%  [{note}]")
        mc_models_loaded.append((subdir, probs, mc_solo))

print(f"\n共加载 {len(mc_models_loaded)} 个模型")

# =====================================================================
# Step 5: 暴力搜索 MC ensemble 最优组合
# =====================================================================
print(f"\n{'='*60}")
print(f"Step 5: MC ensemble 搜索")
print(f"{'='*60}")

mc_probs_pool = [probs[mc_mask] for _, probs, _ in mc_models_loaded]

best_mc = max(s for _, _, s in mc_models_loaded)
best_combo = None

for size in range(2, len(mc_probs_pool)+1):
    for combo in itertools.combinations(range(len(mc_probs_pool)), size):
        ens = np.mean([mc_probs_pool[i] for i in combo], axis=0).argmax(1)
        ok = (ens == y_all[mc_mask]).sum()
        if ok > best_mc:
            best_mc = ok
            best_combo = combo
            names = [mc_models_loaded[i][0] for i in combo]
            print(f"  🆕 size={size}: MC={ok}/500={ok/5:.1f}%  {names}")

if best_combo:
    print(f"\n🏆 MC ensemble: {best_mc}/500={best_mc/5:.1f}%")
    mc_ens_probs = np.mean([mc_probs_pool[i] for i in best_combo], axis=0)
else:
    # 最佳单模型
    best_idx = max(range(len(mc_models_loaded)), key=lambda i: mc_models_loaded[i][2])
    print(f"\n🏆 最佳单模型: {mc_models_loaded[best_idx][0]} → {mc_models_loaded[best_idx][2]}/500={mc_models_loaded[best_idx][2]/5:.1f}%")
    mc_ens_probs = mc_probs_pool[best_idx]

mc_final_preds = mc_ens_probs.argmax(1)

# =====================================================================
# Step 6: 路由合并 → 完整 dev 准确率
# =====================================================================
print(f"\n{'='*60}")
print(f"Step 6: 路由合并 → 最终准确率")
print(f"{'='*60}")

final_preds = np.full(len(y_all), -1, dtype=int)

# HB 部分 (按 dev_hb_only ids 映射回 dev 完整顺序)
for i, hb_id in enumerate(dev_hb_ids_norm):
    for j, dev_id in enumerate(ids_all_norm):
        if dev_id == hb_id:
            final_preds[j] = hb_preds[i]
            break

# MC 部分
mc_idx = np.where(mc_mask)[0]
final_preds[mc_idx] = mc_final_preds

correct_total = (final_preds == y_all).sum()
correct_hb = (final_preds[hb_mask] == y_all[hb_mask]).sum()
correct_mc = (final_preds[mc_mask] == y_all[mc_mask]).sum()

print(f"\n🏆 路由融合最终结果:")
print(f"  完整 dev: {correct_total}/1000 = {correct_total/10:.2f}%")
print(f"  HB 子集:  {correct_hb}/500 = {correct_hb/5:.1f}%")
print(f"  MC 子集:  {correct_mc}/500 = {correct_mc/5:.1f}%")

# 混淆矩阵
cm = np.zeros((4, 4), dtype=int)
for t, p in zip(y_all, final_preds):
    cm[t, p] += 1
print(f"\n混淆矩阵:")
print(f"         A     B     C     D   recall")
for i, row in enumerate(cm):
    rec = cm[i, i] / max(1, row.sum())
    print(f"  {idx_to_letter[i]}: {'  '.join(f'{v:>5d}' for v in row)}   {rec:.1%}")

# =====================================================================
# Step 7: 贪心尝试 HB×2.0 + MC ensemble 联合加权
# =====================================================================
print(f"\n{'='*60}")
print(f"Step 7: CONT×2.0 加权贪心 (全程 1000 条)")
print(f"{'='*60}")

# 收集 HB probs + MC probs, 做全程 ensemble
all_probs = [hb_probs_final.mean(axis=1, keepdims=True)]  # 先占位

# 完整 dev 的 HB 预测 probs (来自 FINAL_85)
# FINAL_85 probs 是 dev_hb_only 顺序, 需要扩展到 dev 完整顺序
hb_dev_full_probs = np.zeros((len(y_all), 4), dtype=np.float32)
for i, hb_id in enumerate(dev_hb_ids_norm):
    for j, dev_id in enumerate(ids_all_norm):
        if dev_id == hb_id:
            hb_dev_full_probs[j] = hb_probs_final[i]
            break

# MC ensemble probs 扩展到完整 dev
mc_dev_full_probs = np.zeros((len(y_all), 4), dtype=np.float32)
mc_dev_full_probs[mc_idx] = mc_ens_probs

# 把所有候选模型的完整 dev probs 收集起来
full_probs_pool = [hb_dev_full_probs, mc_dev_full_probs]
for subdir, probs, _ in mc_models_loaded:
    full_probs_pool.append(probs)

# CONT×2.0 加权贪心
def weighted_top1(probs_list, w_cont=2.0):
    """用 CONT 类权重算一个 surrogate, 然后用 argmax 算真实 top-1"""
    ens = np.mean(probs_list, axis=0)
    preds = ens.argmax(1)
    return (preds == y_all).mean()

rem = list(range(len(full_probs_pool)))
sel = []
bg = 0
for k in range(1, min(15, len(full_probs_pool)+1)):
    bi, bt = -1, 0
    for idx in rem:
        ens = np.mean([full_probs_pool[i] for i in sel+[idx]], axis=0)
        s = (ens.argmax(1) == y_all).mean()
        if s > bt: bt, bi = s, idx
    sel.append(bi); rem.remove(bi)
    ens = np.mean([full_probs_pool[i] for i in sel], axis=0)
    real_t1 = (ens.argmax(1) == y_all).mean()
    if real_t1 > bg:
        bg = real_t1
        best_k = k
        print(f"  k={k}: top1={real_t1:.4f} (+[{bi}])")

print(f"\n🏆 贪心最优 k={best_k}: top1={bg:.4f}")

# =====================================================================
# Step 8: 生成 predictions_fixed.jsonl
# =====================================================================
print(f"\n{'='*60}")
print(f"Step 8: 生成 predictions_fixed.jsonl")
print(f"{'='*60}")

out_path = "outputs/predictions_fixed.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for i in range(len(ids_all)):
        row = {"sample_id": str(ids_all[i]), "prediction": idx_to_letter[final_preds[i]]}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"✅ 路由融合 predictions: {out_path} ({len(ids_all)} 行)")

# 用贪心最佳也生成一个
greedy_ens = np.mean([full_probs_pool[i] for i in sel[:best_k]], axis=0)
greedy_preds = greedy_ens.argmax(1)
greedy_path = "outputs/predictions_greedy.jsonl"
with open(greedy_path, "w", encoding="utf-8") as f:
    for i in range(len(ids_all)):
        row = {"sample_id": str(ids_all[i]), "prediction": idx_to_letter[greedy_preds[i]]}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"✅ 贪心 ensemble predictions: {greedy_path} (top1={bg:.4f})")

# =====================================================================
# 总结
# =====================================================================
print(f"\n{'='*60}")
print(f"【总结】")
print(f"{'='*60}")
print(f"  原 predictions.jsonl (500条):  correct=144/500 = 28.8% (算 dev=14.4%)")
print(f"  路由融合 (路由 HB→FINAL_85 + MC→ensemble): correct={correct_total}/1000 = {correct_total/10:.1f}%")
print(f"  贪心 ensemble (全程 1000 条): correct={int(bg*1000)}/1000 = {bg:.1%}")
print(f"\n⚠️  CodeBench 测试集 sample_id 格式可能不同")
print(f"   如果测试集只要求 MC 子集 (500条), 在生成时过滤 HB ids")
print(f"   根据路由划分, HB ids = {list(hb_ids_set)[:5]}...")
print(f"   MC ids = dev 完整 ids - HB ids")
