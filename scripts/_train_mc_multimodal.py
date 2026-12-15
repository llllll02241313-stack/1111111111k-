# -*- coding: utf-8 -*-
"""MC 多模态训练：音频 + RoBERTa 文本 → 选 A/B/C/D

数据准备:
  - dev_mc_only.npz: 500 条音频特征 (500,1,64,1280) + y 标签
  - dev_text.npz: 500 MC 条 prompt + ABCD + answer
  - train_mc_only.npz: 10000 条音频 (10000,1,64,1280) + y
  - train_mc_text.npz: 10000 条 prompt + ABCD + answer

策略:
  1. RoBERTa 预编码所有 prompt+option 组合 → 4×768 向量
  2. 音频 (1,64,1280) → Conv2d → 简单池化 → 2048 向量
  3. 音频向量 × 每个选项文本向量 → 点积 + MLP → score
  4. 选 score 最高的选项 = 预测
"""

import os, sys, time, json, numpy as np
os.chdir(r"d:\具身大作业\HEARTBEAT_challenge_baseline-main")

# ====== 先检查环境 ======
import torch
print(f"PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ====== 加载数据 ======
print("\n加载数据...")
dev_audio = np.load("outputs/features/dev_mc_only.npz")
dev_text = np.load("outputs/features/dev_text.npz")
train_audio = np.load("outputs/features/train_mc_only.npz")
train_text = np.load("outputs/features/train_mc_text.npz")

# dev 只取 MC 子集
mc_mask = dev_text['is_hb'] == False
dev_text_mc = {k: dev_text[k][mc_mask] for k in dev_text.files}
print(f"dev MC: {len(dev_text_mc['sample_id'])} 条")

# 验证 ID 对齐
dev_mc_ids = set(dev_audio['ids'].tolist())
dev_text_mc_ids = set(dev_text_mc['sample_id'].tolist())
train_mc_ids = set(train_audio['ids'].tolist())
train_text_ids = set(train_text['sample_id'].tolist())
print(f"dev audio IDs ∩ text IDs: {len(dev_mc_ids & dev_text_mc_ids)}/{len(dev_mc_ids)}")
print(f"train audio IDs ∩ text IDs: {len(train_mc_ids & train_text_ids)}/{len(train_mc_ids)}")

# ====== 准备选项映射 ======
OPTION_LETTERS = ['A', 'B', 'C', 'D']
def option_text(npz, idx, letter):
    key = f'options_{letter}'
    return str(npz[key][idx])

# ====== RoBERTa 编码 ======
from transformers import AutoTokenizer, AutoModel

roberta_path = "models/chinese-roberta-wwm-ext"
print(f"\n加载 RoBERTa: {roberta_path}")
tokenizer = AutoTokenizer.from_pretrained(roberta_path)
roberta = AutoModel.from_pretrained(roberta_path).to(device).eval()

@torch.no_grad()
def encode_text(prompt, option_text_val):
    """Encode prompt + option → 768d vector"""
    text = f"{prompt} [SEP] {option_text_val}"
    enc = tokenizer(text, max_length=256, truncation=True, padding='max_length', 
                    return_tensors='pt').to(device)
    out = roberta(**enc)
    return out.last_hidden_state[:, 0, :].cpu().numpy()[0]  # CLS token

# 预编码所有 train + dev 的 4 个选项文本
print("\n预编码 train 选项文本 (10000×4)...")
train_N = len(train_text['sample_id'])
train_opt_vecs = np.zeros((train_N, 4, 768), dtype=np.float32)

for i in range(train_N):
    prompt = str(train_text['prompt'][i])
    for oi, letter in enumerate(OPTION_LETTERS):
        opt_txt = str(train_text[f'options_{letter}'][i])
        train_opt_vecs[i, oi] = encode_text(prompt, opt_txt)
    if (i+1) % 2000 == 0: print(f"  已编 {i+1}/{train_N} ({time.time()-t0:.0f}s)" if 't0' in dir() else f"  {i+1}/{train_N}")

t0 = time.time()
print("\n预编码 dev 选项文本 (500×4)...")
dev_N = len(dev_text_mc['sample_id'])
dev_opt_vecs = np.zeros((dev_N, 4, 768), dtype=np.float32)
for i in range(dev_N):
    prompt = str(dev_text_mc['prompt'][i])
    for oi, letter in enumerate(OPTION_LETTERS):
        opt_txt = str(dev_text_mc[f'options_{letter}'][i])
        dev_opt_vecs[i, oi] = encode_text(prompt, opt_txt)
print(f"dev 编码完成 ({time.time()-t0:.1f}s)")

# ====== 音频特征预处理 ======
dev_X = dev_audio['X'].astype(np.float32)  # (500, 1, 64, 1280)
dev_y_text = dev_text_mc['answer']  # ['A', 'B', ...]
dev_y = np.array([OPTION_LETTERS.index(a) if a in OPTION_LETTERS else -1 for a in dev_y_text])

train_X = train_audio['X'].astype(np.float32)  # (10000, 1, 64, 1280)
train_y_text = train_text['answer']
train_y = np.array([OPTION_LETTERS.index(a) if a in OPTION_LETTERS else -1 for a in train_y_text])

print(f"\ntrain X: {train_X.shape}, y: {train_y.shape}, unique: {np.unique(train_y)}")
print(f"dev X: {dev_X.shape}, y: {dev_y.shape}, unique: {np.unique(dev_y)}")

# ====== MC 模型 ======
class MCModel(torch.nn.Module):
    def __init__(self, text_dim=768, audio_dim=2048, hidden_dim=256):
        super().__init__()
        # 音频编码器: (1, 64, 1280) → Conv → Pool → 2048
        self.audio_enc = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, stride=2, padding=1),  # → (32, 32, 640)
            torch.nn.BatchNorm2d(32), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, stride=2, padding=1), # → (64, 16, 320)
            torch.nn.BatchNorm2d(64), torch.nn.ReLU(),
            torch.nn.Conv2d(64, 128, 3, stride=2, padding=1), # → (128, 8, 160)
            torch.nn.BatchNorm2d(128), torch.nn.ReLU(),
            torch.nn.Conv2d(128, 256, 3, stride=2, padding=1),# → (256, 4, 80)
            torch.nn.BatchNorm2d(256), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1),  # → (256, 1, 1)
            torch.nn.Flatten(),
        )
        self.audio_proj = torch.nn.Linear(256, audio_dim)
        
        # 融合: audio 向量 (2048) 和 每个 option 文本向量 (768) 拼接
        self.fusion = torch.nn.Sequential(
            torch.nn.Linear(audio_dim + text_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),  # score for each option
        )
    
    def forward(self, audio, text_opts):
        """
        audio: (B, 1, 64, 1280)
        text_opts: (B, 4, 768) — 4个选项的文本向量
        return: (B, 4) — 每个选项的 score
        """
        B = audio.shape[0]
        a = self.audio_enc(audio)  # (B, 256)
        a = self.audio_proj(a).unsqueeze(1).expand(-1, 4, -1)  # (B, 4, 2048)
        
        # 拼接
        combined = torch.cat([a, text_opts], dim=-1)  # (B, 4, 2048+768)
        # 对每个选项分别过 MLP
        combined_flat = combined.reshape(B * 4, -1)
        scores = self.fusion(combined_flat).reshape(B, 4)
        return scores

# ====== 训练 ======
model = MCModel().to(device)
print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
criterion = torch.nn.CrossEntropyLoss()

train_X_t = torch.from_numpy(train_X).to(device, dtype=torch.float32)
train_opt_t = torch.from_numpy(train_opt_vecs).to(device)
train_y_t = torch.from_numpy(train_y).to(device)

dev_X_t = torch.from_numpy(dev_X).to(device, dtype=torch.float32)
dev_opt_t = torch.from_numpy(dev_opt_vecs).to(device)
dev_y_t = torch.from_numpy(dev_y).to(device)

BATCH_SIZE = 32
EPOCHS = 15
best_acc = 0.0
history = []

print(f"\n==== 开始训练 MC 多模态模型 ====")
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    perm = torch.randperm(train_N, device=device)
    total_loss = 0; total_correct = 0; total_samples = 0
    
    for start in range(0, train_N, BATCH_SIZE):
        idx = perm[start:start+BATCH_SIZE]
        xa = train_X_t[idx]
        xt = train_opt_t[idx]
        y = train_y_t[idx]
        
        logits = model(xa, xt)
        loss = criterion(logits, y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * len(idx)
        pred = logits.argmax(dim=1)
        total_correct += (pred == y).sum().item()
        total_samples += len(idx)
    
    scheduler.step()
    train_acc = total_correct / total_samples
    train_loss = total_loss / total_samples
    
    # 验证
    model.eval()
    with torch.no_grad():
        dev_logits = model(dev_X_t, dev_opt_t)
        dev_pred = dev_logits.argmax(dim=1)
        dev_acc = (dev_pred == dev_y_t).float().mean().item()
    
    dt = time.time() - t0
    flag = " ✅ NEW BEST" if dev_acc > best_acc else ""
    print(f"Epoch {epoch:2d}: train={train_acc:.4f} loss={train_loss:.4f} | dev={dev_acc:.4f} | {dt:.1f}s{flag}")
    history.append({'epoch': epoch, 'train_acc': train_acc, 'dev_acc': dev_acc})
    
    if dev_acc > best_acc:
        best_acc = dev_acc
        torch.save(model.state_dict(), "outputs/mc_multimodal_best.pt")

print(f"\n🏆 Best dev MC 准确率: {best_acc:.4f}")

# ====== 保存 dev 预测结果 ======
model.load_state_dict(torch.load("outputs/mc_multimodal_best.pt"))
model.eval()
with torch.no_grad():
    dev_logits = model(dev_X_t, dev_opt_t)
    dev_probs = dev_logits.softmax(dim=1).cpu().numpy()
    dev_pred_idx = dev_logits.argmax(dim=1).cpu().numpy()
    dev_pred_letter = [OPTION_LETTERS[i] for i in dev_pred_idx]

# 保存 dev MC 预测 probs (给后续路由用)
np.savez(
    "outputs/probs_dev_mc_multimodal.npz",
    probs=dev_probs,
    pred_letter=np.array(dev_pred_letter),
    true_letter=dev_y_text,
    ids=dev_text_mc['sample_id'],
    acc=dev_acc,
)
print(f"✅ dev MC 预测已保存 (acc={dev_acc:.4f})")

# ====== 也跑 train 预测 (如果有 test) ======
# 当前只知道 dev MC 结果
