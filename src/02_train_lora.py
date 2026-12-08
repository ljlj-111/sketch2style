# %% [markdown]
# # 02. 화풍 LoRA 학습 (Stable Diffusion 1.5 + diffusers)
#
# - 베이스 모델: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
# - 학습 스크립트: https://github.com/huggingface/diffusers/tree/v0.43.0/examples/text_to_image (`train_text_to_image_lora.py`, v0.43.0 고정)
# - LoRA 논문: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
#
# **원리 요약 (발표 기술 설명용)**
# - SD 는 VAE 인코더로 이미지를 64×64×4 latent 로 압축한 뒤(lec07 VAE), U-Net 이 텍스트(CLIP 텍스트 인코더, Transformer: lec06) 조건 하에 노이즈를 예측하도록 학습합니다.
# - LoRA 는 U-Net 어텐션의 가중치 W 를 고정하고 ΔW = B·A (rank r) 만 학습합니다. SD1.5 전체 약 860M 파라미터 중 수 MB 수준만 학습하므로 T4 한 장으로 가능합니다.
# - 손실: ‖ε − ε_θ(z_t, t, c)‖² (노이즈 예측 MSE)
#
# 런타임은 GPU (T4 / L4 / A100 모두 동작). 기본 설정(rank 16, 최대 2000 step, 유효 배치 4)은 T4 약 2~2.5시간, L4 약 1시간, A100 약 30~40분.

# %%
from google.colab import drive
drive.mount('/content/drive')
BASE = "/content/drive/MyDrive/sketch2style"
import torch
assert torch.cuda.is_available(), "GPU 가 없습니다. 런타임 > 런타임 유형 변경 > T4 GPU 를 선택한 뒤 다시 실행하세요."
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% [markdown]
# ## 1. 설치
# 학습 스크립트와 라이브러리 버전이 어긋나지 않도록 **릴리스 v0.43.0 으로 고정**합니다.
# (처음에는 main 브랜치를 받았는데, main 은 매일 바뀌어서 개발 버전을 요구하는 등 재현이 안 되는 문제가 있었음)

# %%
%cd /content
!git clone -q --depth 1 --branch v0.43.0 https://github.com/huggingface/diffusers.git diffusers || echo "이미 클론됨"
!pip -q install -r diffusers/examples/text_to_image/requirements.txt
# 검증한 버전 조합으로 고정 (코랩 기본 패키지와 섞이면 huggingface_hub 버전 충돌이 날 수 있음)
!pip -q install "diffusers==0.43.0" "transformers==5.27.0" "accelerate==1.16.0" "peft==0.22.0" "huggingface_hub==2.6.0" "datasets==5.2.0"
!pip -q uninstall -y torchao   # 구버전 torchao 가 깔려 있으면 peft 가 LoRA 생성·로딩 중 ImportError 를 냄 (Kaggle 에서 실제 발생)
!accelerate config default --mixed_precision fp16

# %% [markdown]
# ## 2. 하이퍼파라미터
# ablation 실험을 하려면 RANK / STEPS 만 바꿔서 이 노트북을 다시 실행하세요. 결과는 `outputs/lora_r{RANK}_s{STEPS}` 에 따로 저장되고, 04 노트북이 모두 찾아서 비교합니다.

# %%
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
STYLE_TRIGGER = "joseon painting style"   # 01 노트북과 같아야 함
RANK = 16
import os
N_TRAIN = len([f for f in os.listdir(f"{BASE}/data/processed/train") if f.endswith(".jpg")])
assert N_TRAIN >= 50, f"학습 이미지가 {N_TRAIN}장뿐입니다. 01 노트북을 먼저 끝까지 실행하세요."
# 데이터 수에 맞춰 step 자동 설정: 유효 배치 4 기준 약 10 epoch (최소 1000, 최대 2000) → 적은 데이터에서 과적합 방지
STEPS = min(2000, max(1000, (N_TRAIN * 10 // 4) // 100 * 100))
print(f"train {N_TRAIN}장 → STEPS {STEPS}")
LR = 1e-4
# GPU 메모리에 맞춰 자동 설정 (유효 배치는 항상 4 로 같음 → 결과는 GPU 종류와 무관하게 비교 가능)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3
if VRAM_GB >= 20:            # L4(24GB) / A100(40GB+): 한 번에 4장, 체크포인팅 없이 → 빠름
    BATCH, GRAD_ACC, GC = 4, 1, ""
else:                        # T4(16GB): 1장씩 4번 누적, gradient checkpointing 으로 메모리 절약
    BATCH, GRAD_ACC, GC = 1, 4, "--gradient_checkpointing"
print(f"GPU {torch.cuda.get_device_name(0)} {VRAM_GB:.0f}GB → batch {BATCH} x accum {GRAD_ACC} {GC}")
RES = 512
SEED = 42

TRAIN_DIR_DRIVE = f"{BASE}/data/processed/train"
TRAIN_DIR = "/content/train_local"          # Drive 는 읽기가 느려서 로컬 디스크로 복사해 학습
OUTPUT_DIR = f"{BASE}/outputs/lora_r{RANK}_s{STEPS}"
print(OUTPUT_DIR)
!rm -rf "{TRAIN_DIR}" && cp -r "{TRAIN_DIR_DRIVE}" "{TRAIN_DIR}" && ls "{TRAIN_DIR}" | wc -l

# %% [markdown]
# ## 3. 학습
# - `--checkpointing_steps` 로 500 step 마다 Drive 에 저장합니다. **코랩 연결이 끊겨도 같은 셀을 다시 실행하면 `--resume_from_checkpoint latest` 로 이어서 학습**합니다.
# - T4 는 bf16 미지원 → fp16 사용. `--mixed_precision` 은 accelerate 와 **스크립트 인자 양쪽에** 줘야 함 (스크립트 쪽이 빠지면 LoRA 가중치가 fp32 로 변환되지 않아 `Attempting to unscale FP16 gradients` 오류).
# - 검증 이미지 생성(`--validation_prompt`)은 끄고, 학습 후 아래 5번 셀에서 직접 전/후 비교를 만듭니다 (학습 시간 절약 + 학습 도중 실패 지점 줄이기).
# - 8-bit Adam(bitsandbytes)은 쓰지 않습니다. LoRA 파라미터는 수 MB 라서 메모리 이득이 거의 없고, bitsandbytes 버전 문제로 실패할 위험만 있음.

# %%
!accelerate launch --mixed_precision="fp16" /content/diffusers/examples/text_to_image/train_text_to_image_lora.py \
  --pretrained_model_name_or_path="{MODEL}" \
  --train_data_dir="{TRAIN_DIR}" \
  --image_column="image" --caption_column="text" \
  --resolution={RES} --center_crop --random_flip \
  --train_batch_size={BATCH} --gradient_accumulation_steps={GRAD_ACC} \
  {GC} \
  --max_train_steps={STEPS} --learning_rate={LR} \
  --lr_scheduler="cosine" --lr_warmup_steps=100 \
  --rank={RANK} --seed={SEED} \
  --mixed_precision="fp16" \
  --dataloader_num_workers=2 \
  --checkpointing_steps=500 --checkpoints_total_limit=2 \
  --resume_from_checkpoint="latest" \
  --report_to="tensorboard" \
  --output_dir="{OUTPUT_DIR}"

# 셸 명령(!)은 실패해도 노트북이 멈추지 않으므로, 결과 파일로 성공 여부를 확인
assert os.path.exists(f"{OUTPUT_DIR}/pytorch_lora_weights.safetensors"), "LoRA 학습이 실패했습니다. 위 출력에서 Traceback 을 찾아 확인하세요."
print("학습 완료:", OUTPUT_DIR)

# %% [markdown]
# ## 4. 학습 곡선 — `outputs/figures/` 에 PNG 로 저장되니 그대로 발표자료에 넣으세요

# %%
import glob, numpy as np, matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
pts = {}
for ev in glob.glob(f"{OUTPUT_DIR}/logs/**/events.out.tfevents.*", recursive=True):
    ea = EventAccumulator(ev); ea.Reload()
    if "train_loss" in ea.Tags().get("scalars", []):
        for e in ea.Scalars("train_loss"): pts[e.step] = e.value     # 이어 학습한 경우 여러 파일을 step 기준으로 합침
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
if pts:
    st = np.array(sorted(pts)); lo = np.array([pts[k] for k in st])
    k = max(1, len(lo) // 50); sm = np.convolve(lo, np.ones(k) / k, mode="valid")
    plt.figure(figsize=(7, 3))
    plt.plot(st, lo, alpha=0.25, label="train_loss"); plt.plot(st[k - 1:], sm, label=f"moving avg ({k})")
    plt.xlabel("step"); plt.ylabel("noise MSE"); plt.title(f"LoRA r{RANK} training loss"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/lora_r{RANK}_s{STEPS}_loss.png", dpi=150); plt.show()
else:
    print("손실 로그를 찾지 못했습니다:", OUTPUT_DIR + "/logs")

# %% [markdown]
# ## 5. 빠른 확인: LoRA 없음 vs 있음 (같은 시드)

# %%
import torch, os
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, safety_checker=None).to("cuda")
pipe.load_lora_weights(OUTPUT_DIR, adapter_name="style")

prompts = [f"{STYLE_TRIGGER}, a tiger sitting under a pine tree",
           f"{STYLE_TRIGGER}, two magpies on a plum branch",
           f"{STYLE_TRIGGER}, a university campus building with students"]
fig, ax = plt.subplots(2, len(prompts), figsize=(4 * len(prompts), 8.5))
for j, p in enumerate(prompts):
    for i, scale in enumerate([0.0, 1.0]):
        pipe.set_adapters(["style"], adapter_weights=[scale])
        g = torch.Generator("cuda").manual_seed(SEED)
        img = pipe(p, num_inference_steps=30, guidance_scale=7.5, generator=g).images[0]
        ax[i, j].imshow(img); ax[i, j].axis("off")
        ax[i, j].set_title(f"LoRA {scale} | {p[len(STYLE_TRIGGER)+2:][:30]}", fontsize=8)
plt.tight_layout()
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
plt.savefig(f"{BASE}/outputs/figures/lora_r{RANK}_s{STEPS}_before_after.png", dpi=150)
plt.show()
