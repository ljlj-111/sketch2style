# %% [markdown]
# # 04. pix2pix 베이스라인 (lec08 GAN) + 정량 평가 / ablation
#
# - pix2pix 논문: Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017
# - 공식 구현 참고: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix (여기서는 같은 구조를 간단히 재구현)
#
# **비교 대상 (같은 테스트 스케치 입력)**
# | 방법 | 설명 |
# |---|---|
# | pix2pix | 우리 데이터(약 700쌍)로 처음부터 학습한 조건부 GAN (U-Net G + PatchGAN D) |
# | SD+ControlNet | 사전학습 foundation 모델, 화풍 학습 없음 (LoRA 0) |
# | SD+ControlNet+LoRA | 우리 화풍 LoRA 적용 (rank/step 별) |
#
# **지표**
# - KID (Kernel Inception Distance): 실제 화풍 이미지 분포와의 거리, 낮을수록 좋음. 표본이 적을 때 FID 보다 안정적이라 주 지표로 씀
# - CLIP-style: 생성 이미지와 화풍 설명 문장의 CLIP 유사도 → 화풍 반영도
# - CLIP-content: 생성 이미지와 캡션(트리거 제외)의 유사도 → 내용 보존도
# - Edge-IoU: 생성 이미지에서 다시 뽑은 선과 입력 스케치의 겹침 → 구도 보존도

# %%
from google.colab import drive
drive.mount('/content/drive')
BASE = "/content/drive/MyDrive/sketch2style"
!pip -q install "diffusers==0.43.0" "transformers==5.27.0" "accelerate==1.16.0" "peft==0.22.0" "huggingface_hub==2.6.0" controlnet_aux "torchmetrics[image]==1.9.0" "torch-fidelity==0.4.0"   # 검증한 버전 조합
!pip -q uninstall -y torchao   # 구버전 torchao 가 깔려 있으면 peft 가 LoRA 생성·로딩 중 ImportError 를 냄 (Kaggle 에서 실제 발생)

# %%
import os, glob, json, random, time
import numpy as np, torch, torch.nn as nn
from PIL import Image
import matplotlib.pyplot as plt

STYLE_TRIGGER = "joseon painting style"   # 01 노트북과 같아야 함
STYLE_TEXT = "a traditional Korean painting from the Joseon dynasty"    # CLIP-style 기준 문장
PROC, SKETCH = f"{BASE}/data/processed", f"{BASE}/data/sketch"
OUT = f"{BASE}/outputs"
for d in ["pix2pix", "eval", "figures"]: os.makedirs(f"{OUT}/{d}", exist_ok=True)
device = "cuda"
assert torch.cuda.is_available(), "GPU 가 없습니다. 런타임 > 런타임 유형 변경 > T4 GPU 를 선택하세요."
torch.manual_seed(0); random.seed(0); np.random.seed(0)

# %% [markdown]
# ## Part A. pix2pix 학습 (256×256)

# %%
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
import torchvision.transforms.functional as TF

class PairDS(Dataset):
    def __init__(self, split, size=256, train=True):
        self.imgs = sorted(glob.glob(f"{PROC}/{split}/*.jpg"))
        self.size, self.train = size, train
        # Drive 읽기가 느리므로 처음에 한 번만 읽어 메모리에 보관 (256px 수백 장 = 수십 MB)
        self.cache = [(Image.open(p.replace("/processed/", "/sketch/").replace(".jpg", ".png")).convert("RGB").resize((size, size)),
                       Image.open(p).convert("RGB").resize((size, size))) for p in tqdm(self.imgs, desc=f"{split} 로딩")]
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        x, y = self.cache[i]
        if self.train and random.random() < 0.5:           # 입력/정답을 같이 뒤집어야 함
            x, y = TF.hflip(x), TF.hflip(y)
        n = lambda im: TF.to_tensor(im) * 2 - 1
        return n(x), n(y)

def down(i, o, norm=True):
    l = [nn.Conv2d(i, o, 4, 2, 1, bias=not norm)]
    if norm: l.append(nn.BatchNorm2d(o))
    return nn.Sequential(*l, nn.LeakyReLU(0.2, True))

def up(i, o, drop=False):
    l = [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o)]
    if drop: l.append(nn.Dropout(0.5))
    return nn.Sequential(*l, nn.ReLU(True))

class UNetG(nn.Module):              # 256 → 1 → 256, skip connection (lec04 U-Net)
    def __init__(self):
        super().__init__()
        self.d = nn.ModuleList([down(3, 64, False), down(64, 128), down(128, 256), down(256, 512),
                                down(512, 512), down(512, 512), down(512, 512)])
        self.bottom = nn.Sequential(nn.Conv2d(512, 512, 4, 2, 1), nn.ReLU(True))
        self.u = nn.ModuleList([up(512, 512, True), up(1024, 512, True), up(1024, 512, True), up(1024, 512),
                                up(1024, 256), up(512, 128), up(256, 64)])
        self.final = nn.Sequential(nn.ConvTranspose2d(128, 3, 4, 2, 1), nn.Tanh())
    def forward(self, x):
        skips = []
        for d in self.d:
            x = d(x); skips.append(x)
        x = self.bottom(x)
        for u, s in zip(self.u, reversed(skips)):
            x = torch.cat([u(x), s], 1)
        return self.final(x)

class PatchD(nn.Module):             # 70×70 PatchGAN: 패치 단위 진짜/가짜 판별
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(down(6, 64, False), down(64, 128), down(128, 256),
                                 nn.Conv2d(256, 512, 4, 1, 1, bias=False), nn.BatchNorm2d(512), nn.LeakyReLU(0.2, True),
                                 nn.Conv2d(512, 1, 4, 1, 1))
    def forward(self, x, y): return self.net(torch.cat([x, y], 1))

def init_w(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)): nn.init.normal_(m.weight, 0, 0.02)
    if isinstance(m, nn.BatchNorm2d): nn.init.normal_(m.weight, 1, 0.02); nn.init.zeros_(m.bias)

# %%
EPOCHS, BS, LAMBDA_L1 = 100, 4, 100   # T4 약 25분, A100 약 10분
dl = DataLoader(PairDS("train"), batch_size=BS, shuffle=True, num_workers=0, drop_last=True)
G, D = UNetG().to(device), PatchD().to(device)
G.apply(init_w); D.apply(init_w)
optG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
optD = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
bce, l1 = nn.BCEWithLogitsLoss(), nn.L1Loss()
CKPT = f"{OUT}/pix2pix/ckpt.pt"
start, hist = 0, {"G_gan": [], "G_l1": [], "D": []}
if os.path.exists(CKPT):                                    # 코랩 끊김 대비 이어 학습
    ck = torch.load(CKPT, map_location=device)
    G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
    optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
    start, hist = ck["epoch"] + 1, ck["hist"]
    print("resume from epoch", start)

t0 = time.time()
for ep in range(start, EPOCHS):
    G.train(); D.train()
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        fake = G(x)
        # D: 진짜 쌍 → 1, 가짜 쌍 → 0
        pr, pf = D(x, y), D(x, fake.detach())
        lossD = 0.5 * (bce(pr, torch.ones_like(pr)) + bce(pf, torch.zeros_like(pf)))
        optD.zero_grad(); lossD.backward(); optD.step()
        # G: D 를 속이기 + L1 로 정답과 가깝게
        pf = D(x, fake)
        g_gan, g_l1 = bce(pf, torch.ones_like(pf)), l1(fake, y)
        lossG = g_gan + LAMBDA_L1 * g_l1
        optG.zero_grad(); lossG.backward(); optG.step()
    hist["G_gan"].append(g_gan.item()); hist["G_l1"].append(g_l1.item()); hist["D"].append(lossD.item())
    if (ep + 1) % 10 == 0:
        print(f"ep {ep+1}/{EPOCHS} D {lossD.item():.3f} G_gan {g_gan.item():.3f} L1 {g_l1.item():.3f} ({time.time()-t0:.0f}s)")
    if (ep + 1) % 25 == 0 or ep + 1 == EPOCHS:
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                    "optD": optD.state_dict(), "epoch": ep, "hist": hist}, CKPT)

# %%
plt.figure(figsize=(8, 3))
for k, v in hist.items(): plt.plot(v, label=k)
plt.legend(); plt.xlabel("epoch"); plt.title("pix2pix losses"); plt.tight_layout()
plt.savefig(f"{OUT}/figures/pix2pix_loss.png", dpi=150); plt.show()

# %% [markdown]
# ## Part B. 테스트셋 생성 (모든 방법, 같은 스케치·같은 시드)

# %%
test_imgs = sorted(glob.glob(f"{PROC}/test/*.jpg"))
meta = {json.loads(l)["file_name"]: json.loads(l)["text"] for l in open(f"{PROC}/test/metadata.jsonl", encoding="utf-8")}
content = {k: v.replace(f"{STYLE_TRIGGER}, ", "") for k, v in meta.items()}
results = {}          # method -> list of PIL (512)

G.eval()
with torch.no_grad():
    outs, test_ds = [], PairDS("test", train=False)
    for i, p in enumerate(test_imgs):
        x, _ = test_ds[i]
        y = G(x[None].to(device))[0].cpu()
        outs.append(TF.to_pil_image((y + 1) / 2).resize((512, 512), Image.BICUBIC))
results["pix2pix"] = outs
del G, D; torch.cuda.empty_cache()

# %%
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
cn = ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_scribble", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn,
                                                         torch_dtype=torch.float16, safety_checker=None).to(device)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
pipe.set_progress_bar_config(disable=True)
NEG = "lowres, blurry, watermark, text, signature, deformed"

lora_dirs = sorted(os.path.dirname(p) for p in glob.glob(f"{OUT}/lora_*/pytorch_lora_weights.safetensors"))   # 학습이 끝난 것만
assert lora_dirs, "02 노트북으로 LoRA 를 먼저 학습하세요"
for d in lora_dirs:
    pipe.load_lora_weights(d, adapter_name=os.path.basename(d))
print("LoRA 목록:", [os.path.basename(d) for d in lora_dirs])

@torch.no_grad()
def run_sd(adapter, scale):
    if adapter: pipe.set_adapters([adapter], adapter_weights=[scale])
    else:       pipe.set_adapters([os.path.basename(lora_dirs[0])], adapter_weights=[0.0])   # = LoRA 없음
    out = []
    for p in test_imgs:
        fn = os.path.basename(p)
        ctrl = Image.open(f"{SKETCH}/test/{fn.replace('.jpg', '.png')}").convert("RGB")
        g = torch.Generator(device).manual_seed(42)
        out.append(pipe(meta[fn], image=ctrl, negative_prompt=NEG, num_inference_steps=25,
                        guidance_scale=7.5, generator=g).images[0])
    return out

results["SD+CN (no LoRA)"] = run_sd(None, 0)
for d in lora_dirs:                                     # rank/step ablation
    name = os.path.basename(d)
    results[f"SD+CN+{name}"] = run_sd(name, 1.0)
best = os.path.basename(max(lora_dirs, key=os.path.getmtime))   # LoRA 강도 ablation 은 가장 최근 LoRA 로
for s in [0.4, 0.7]:
    results[f"SD+CN+{best}@{s}"] = run_sd(best, s)

for m, ims in results.items():                          # 생성물 저장 (발표/재현용)
    d = f"{OUT}/eval/samples/{m.replace(' ', '_').replace('+', '_').replace('@', '_s')}"
    os.makedirs(d, exist_ok=True)
    for p, im in zip(test_imgs, ims): im.save(f"{d}/{os.path.basename(p).replace('.jpg', '.png')}")
del pipe; torch.cuda.empty_cache()

# %% [markdown]
# ## Part C. 지표 계산

# %%
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.fid import FrechetInceptionDistance
from transformers import CLIPModel, CLIPProcessor
from controlnet_aux import HEDdetector
from scipy.ndimage import binary_dilation

def to_u8(ims, size=299):
    return torch.stack([torch.from_numpy(np.array(im.convert("RGB").resize((size, size)))).permute(2, 0, 1) for im in ims])

# 런타임이 재시작돼 Part B 결과가 메모리에 없으면, Part B 가 저장한 생성 이미지를 다시 읽음 (Part B 를 다시 돌릴 필요 없음)
test_imgs = sorted(glob.glob(f"{PROC}/test/*.jpg"))
meta = {json.loads(l)["file_name"]: json.loads(l)["text"] for l in open(f"{PROC}/test/metadata.jsonl", encoding="utf-8")}
content = {k: v.replace(f"{STYLE_TRIGGER}, ", "") for k, v in meta.items()}
lora_dirs = sorted(os.path.dirname(p) for p in glob.glob(f"{OUT}/lora_*/pytorch_lora_weights.safetensors"))
best = os.path.basename(max(lora_dirs, key=os.path.getmtime))
if "results" not in globals() or not results:
    sdir = lambda m: f"{OUT}/eval/samples/{m.replace(' ', '_').replace('+', '_').replace('@', '_s')}"
    names = ["pix2pix", "SD+CN (no LoRA)"] + [f"SD+CN+{os.path.basename(d)}" for d in lora_dirs] + [f"SD+CN+{best}@{s}" for s in [0.4, 0.7]]
    results = {m: [Image.open(f"{sdir(m)}/{os.path.basename(p).replace('.jpg', '.png')}").convert("RGB") for p in test_imgs]
               for m in names if os.path.isdir(sdir(m))}
    print("저장된 생성 이미지에서 불러옴:", list(results))
for v in ["pipe", "G", "D", "kid", "fid", "clip_model"]:   # 앞 단계 모델이 GPU 에 남아 있으면 해제
    globals().pop(v, None)
import gc; gc.collect(); torch.cuda.empty_cache()

CHUNK = 32                                             # Inception 에 한 번에 넣는 장수 (전부 한 번에 넣으면 T4 메모리 초과)
def feed(metric, ims_u8, real):
    for i in range(0, len(ims_u8), CHUNK):
        metric.update(ims_u8[i:i + CHUNK].to(device), real=real)

real_paths = sorted(glob.glob(f"{PROC}/train/*.jpg")) + test_imgs      # 화풍 분포 = 실제 그림 전체
real_u8 = to_u8([Image.open(p) for p in real_paths])
n = len(test_imgs)
# 실제 그림 특징은 한 번만 계산하고, 방법마다 생성 이미지 쪽만 초기화 (reset_real_features=False)
kid = KernelInceptionDistance(subset_size=min(n, 50), reset_real_features=False).to(device)
fid = FrechetInceptionDistance(feature=2048, reset_real_features=False).to(device)
feed(kid, real_u8, True); feed(fid, real_u8, True)
del real_u8; torch.cuda.empty_cache()

CLIP_ID = "openai/clip-vit-base-patch16"
clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)

@torch.no_grad()
def clip_score(ims, texts, bs=16):
    """CLIPScore (Hessel et al. 2021) = 100 * max(cos(이미지, 텍스트), 0) 의 평균. 77 토큰 넘는 캡션은 잘라서 계산."""
    out = []
    for i in range(0, len(ims), bs):
        inp = clip_proc(text=texts[i:i + bs], images=[im.convert("RGB") for im in ims[i:i + bs]], return_tensors="pt",
                        padding=True, truncation=True, max_length=77).to(device)
        o = clip_model(**inp)
        a = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
        b = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
        out.append((100 * (a * b).sum(-1).clamp(min=0)).cpu())
    return torch.cat(out).mean().item()

hed = HEDdetector.from_pretrained("lllyasviel/Annotators")

def edge_iou(gen, fn):
    a = np.array(hed(gen, scribble=True).convert("L").resize((256, 256))) > 127
    b = np.array(Image.open(f"{SKETCH}/test/{fn.replace('.jpg', '.png')}").convert("L").resize((256, 256))) > 127
    a, b = binary_dilation(a, iterations=2), binary_dilation(b, iterations=2)
    return (a & b).sum() / max((a | b).sum(), 1)

rows = []
fns = [os.path.basename(p) for p in test_imgs]
for m, ims in results.items():
    kid.reset(); fid.reset()                           # 생성 이미지 쪽만 비워짐 (실제 그림 특징은 유지)
    fake = to_u8(ims)
    feed(kid, fake, False); feed(fid, fake, False)
    kid_m, kid_s = kid.compute()
    fid_v = fid.compute().item()
    cs_style = clip_score(ims, [STYLE_TEXT] * len(ims))
    cs_content = clip_score(ims, [content[f] for f in fns])
    eiou = np.mean([edge_iou(im, f) for im, f in zip(ims, fns)])
    rows.append({"method": m, "KID↓": kid_m.item() * 1000, "KID_std": kid_s.item() * 1000, "FID↓(참고)": fid_v,
                 "CLIP-style↑": cs_style, "CLIP-content↑": cs_content, "Edge-IoU↑": eiou})
    print(rows[-1])

import pandas as pd
res = pd.DataFrame(rows).round(3)
res.to_csv(f"{OUT}/eval/metrics.csv", index=False, encoding="utf-8-sig")
res

# %% [markdown]
# > 테스트 이미지가 수십 장 수준이라 FID 는 편향이 큽니다. 발표에서는 **KID(×1000) 를 주 지표**로, FID 는 참고로만 쓰고 그 이유를 설명하세요 (문제 해결 항목에도 해당).

# %% [markdown]
# ## Part D. 비교 그림 (발표용)

# %%
show = ["pix2pix", "SD+CN (no LoRA)", f"SD+CN+{best}"]
k = min(4, len(test_imgs))
fig, ax = plt.subplots(k, len(show) + 2, figsize=(3 * (len(show) + 2), 3.1 * k), squeeze=False)
for i in range(k):
    fn = os.path.basename(test_imgs[i])
    cols = [("sketch", Image.open(f"{SKETCH}/test/{fn.replace('.jpg', '.png')}"))] + \
           [(m, results[m][i]) for m in show] + [("real", Image.open(test_imgs[i]))]
    for j, (t, im) in enumerate(cols):
        ax[i, j].imshow(im); ax[i, j].axis("off")
        if i == 0: ax[i, j].set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/comparison_grid.png", dpi=150); plt.show()

# LoRA 강도에 따른 화풍/내용 trade-off
sc = res[res.method.str.contains(best) | (res.method == "SD+CN (no LoRA)")].copy()
sc["scale"] = sc.method.apply(lambda m: 0.0 if "no LoRA" in m else float(m.split("@")[1]) if "@" in m else 1.0)
sc = sc.sort_values("scale")
fig, a1 = plt.subplots(figsize=(5, 3.2)); a2 = a1.twinx()
a1.plot(sc.scale, sc["CLIP-style↑"], "o-", label="CLIP-style"); a2.plot(sc.scale, sc["Edge-IoU↑"], "s--", color="gray", label="Edge-IoU")
a1.set_xlabel("LoRA scale"); a1.set_ylabel("CLIP-style"); a2.set_ylabel("Edge-IoU"); fig.legend(loc="lower center", ncol=2)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/lora_scale_tradeoff.png", dpi=150); plt.show()
