# %% [markdown]
# # Sketch2Style 데모 (Kaggle) — 03 노트북의 Kaggle 버전
#
# `kaggle_train_all` 실행이 끝난 뒤 사용합니다. HuggingFace 에 올라간 LoRA 와 테스트 스케치를 내려받아 Gradio 데모를 띄웁니다.
#
# 준비: File → Import Notebook → Link 에 `https://raw.githubusercontent.com/ljlj-111/sketch2style/main/kaggle_demo.ipynb` → Session options 에서 **GPU T4 x2, Internet On** → Add-ons → Secrets 에서 `HF_TOKEN` 체크.
# 실행: **Run All** (화면에서 직접 실행). 마지막 셀에 나오는 `https://….gradio.live` 링크를 열어 데모를 녹화하고, 끝나면 셀을 정지하세요. 마지막 셀은 계속 실행 중인 것이 정상입니다.
# %%
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"        # T4 x2 중 1장만 사용 (설정 단순화)
import torch
assert torch.cuda.is_available(), "GPU 가 없습니다. 오른쪽 Session options 에서 Accelerator 를 GPU T4 x2 로 바꾸세요."
!nvidia-smi --query-gpu=name,memory.total --format=csv

from kaggle_secrets import UserSecretsClient
try:
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    raise RuntimeError("Add-ons → Secrets 에 HF_TOKEN(HuggingFace Write 토큰)을 추가하고 이 노트북에 연결(체크)하세요.")
!pip -q uninstall -y torchao   # Kaggle 기본 torchao 0.10 이 최신 peft 와 충돌 (LoRA 생성 시 ImportError)
from huggingface_hub import login, HfApi
login(token=HF_TOKEN)
HF_USER = HfApi().whoami()["name"]
BASE = "/kaggle/working/sketch2style"
os.makedirs(BASE, exist_ok=True)
print("HF:", HF_USER, "| BASE:", BASE, "| 실행 모드:", os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
# %% [markdown]
# ## HuggingFace 에서 LoRA 와 테스트 데이터 받기

# %%
import glob, json, shutil
from huggingface_hub import snapshot_download
api = HfApi()
models = sorted(api.list_models(author=HF_USER, search="joseon"), key=lambda m: str(m.last_modified or m.created_at or ""))
assert models, "HuggingFace 에 LoRA 모델이 없습니다. kaggle_train_all 을 먼저 끝까지 실행하세요."
MODEL_REPO = models[-1].id
local = snapshot_download(MODEL_REPO)
os.makedirs(f"{BASE}/outputs/lora_from_hub", exist_ok=True)
shutil.copy(f"{local}/pytorch_lora_weights.safetensors", f"{BASE}/outputs/lora_from_hub/")
print("LoRA:", MODEL_REPO)

!pip -q install datasets
from datasets import load_dataset
test = load_dataset(f"{HF_USER}/sketch2style-joseon", split="test")
for d in ["processed", "sketch"]: os.makedirs(f"{BASE}/data/{d}/test", exist_ok=True)
for ex in test:
    fn = ex["file_name"]
    ex["image"].convert("RGB").save(f"{BASE}/data/processed/test/{fn}")
    ex["sketch"].convert("RGB").save(f"{BASE}/data/sketch/test/{fn.replace('.jpg', '.png')}")
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
print("테스트 스케치", len(test), "장")
# %% [markdown]
# ---
# # ▶ 03. 데모
# %% [markdown]
#
# - ControlNet 모델 카드: https://huggingface.co/lllyasviel/control_v11p_sd15_scribble
# - ControlNet 논문: Zhang et al., *Adding Conditional Control to Text-to-Image Diffusion Models*, ICCV 2023
# - 구조: SD U-Net 인코더를 복제한 학습 가능한 사본에 스케치를 넣고, zero-convolution 으로 원래 U-Net 의 skip connection 에 더합니다 (lec04 U-Net 구조 + 조건부 생성).
#   → **ControlNet 이 구도(선)**, **LoRA 가 화풍**, **텍스트가 내용**을 담당합니다.
#
# 마지막 셀의 `share=True` 링크를 열어 데모를 화면 녹화하면 발표 동영상의 결과 데모가 됩니다.

# %%
!pip -q install "diffusers==0.43.0" "transformers==5.27.0" "accelerate==1.16.0" "peft==0.22.0" "huggingface_hub==2.6.0" controlnet_aux "gradio==6.33.0"   # 검증한 버전 조합 (gradio 를 5.x 로 고정하면 huggingface_hub 가 내려가 transformers 가 깨짐)
!pip -q uninstall -y torchao   # 구버전 torchao 가 깔려 있으면 peft 가 LoRA 생성·로딩 중 ImportError 를 냄 (Kaggle 에서 실제 발생)

# %%
import glob, os
import torch
assert torch.cuda.is_available(), "GPU 가 없습니다. Session options 에서 GPU 를 선택한 뒤 다시 실행하세요."
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET = "lllyasviel/control_v11p_sd15_scribble"
STYLE_TRIGGER = "joseon painting style"   # 01 노트북과 같아야 함
# 가장 최근에 학습한 LoRA 를 기본으로 사용 (원하는 폴더로 직접 지정해도 됨)
_loras = sorted(glob.glob(f"{BASE}/outputs/lora_*/pytorch_lora_weights.safetensors"), key=os.path.getmtime)
assert _loras, "학습이 끝난 LoRA 가 없습니다. 02 노트북을 먼저 끝까지 실행하세요."
LORA_DIR = os.path.dirname(_loras[-1])   # 학습 중 끊겨 가중치 파일이 없는 폴더는 건너뜀
print("LoRA:", LORA_DIR)

# %%
import torch, numpy as np
from PIL import Image, ImageFilter, ImageOps
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from controlnet_aux import HEDdetector

controlnet = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    MODEL, controlnet=controlnet, torch_dtype=torch.float16,
    safety_checker=None,          # 그림이 검은 이미지로 막히는 오탐 방지
).to("cuda")
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
pipe.load_lora_weights(LORA_DIR, adapter_name="style")
hed = HEDdetector.from_pretrained("lllyasviel/Annotators")
NEG = "lowres, blurry, watermark, text, signature, deformed"

# %% [markdown]
# ## 1. 입력 전처리
# - **손그림**: Gradio 캔버스는 흰 배경/검은 선(또는 투명 배경)으로 나옵니다. scribble ControlNet 은 **검은 배경/흰 선**을 기대하므로 반전하고, 선을 두껍게 만듭니다. (반전을 빠뜨리면 결과가 엉망이 되는 흔한 실수)
# - **사진/그림 업로드**: HED 로 스케치를 추출합니다.

# %%
def to_pil(x):
    if isinstance(x, dict):                       # gr.Sketchpad / ImageEditor 값
        x = x.get("composite") if x.get("composite") is not None else x.get("background")
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        x = Image.fromarray(x)
    if x.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", x.size, (255, 255, 255, 255))
        x = Image.alpha_composite(bg, x.convert("RGBA"))
    return x.convert("RGB")

def sketch_to_control(x, res=512):
    img = to_pil(x).resize((res, res))
    gray = np.array(img.convert("L"))
    lines = (gray < 128).astype(np.uint8) * 255          # 어두운 선 → 255
    if lines.sum() == 0:
        raise ValueError("빈 캔버스입니다")
    ctrl = Image.fromarray(lines).filter(ImageFilter.MaxFilter(5))  # 선 두껍게
    return ctrl.convert("RGB")

def photo_to_control(x, res=512):
    img = to_pil(x)
    img = ImageOps.fit(img, (res, res))
    return hed(img, scribble=True).convert("RGB").resize((res, res))

@torch.no_grad()
def generate(control, prompt, lora_scale=1.0, cn_scale=1.0, steps=25, seed=42, cfg=7.5):
    pipe.set_adapters(["style"], adapter_weights=[float(lora_scale)])
    g = torch.Generator("cuda").manual_seed(int(seed))
    return pipe(f"{STYLE_TRIGGER}, {prompt}", image=control, negative_prompt=NEG,
                num_inference_steps=int(steps), guidance_scale=cfg,
                controlnet_conditioning_scale=float(cn_scale), generator=g).images[0]

# %% [markdown]
# ## 2. 테스트셋 스케치로 빠른 확인

# %%
import matplotlib.pyplot as plt
sk_files = sorted(glob.glob(f"{BASE}/data/sketch/test/*.png"))[:3]
fig, ax = plt.subplots(len(sk_files), 4, figsize=(14, 3.6 * len(sk_files)), squeeze=False)
for i, f in enumerate(sk_files):
    ctrl = Image.open(f).convert("RGB")
    real = Image.open(f.replace("/sketch/", "/processed/").replace(".png", ".jpg"))
    row = [("sketch", ctrl), ("LoRA 0 (base)", generate(ctrl, "a traditional painting", 0.0)),
           ("LoRA 1.0", generate(ctrl, "a traditional painting", 1.0)), ("real", real)]
    for j, (t, im) in enumerate(row):
        ax[i, j].imshow(im); ax[i, j].set_title(t); ax[i, j].axis("off")
plt.tight_layout(); plt.savefig(f"{BASE}/outputs/figures/demo_test_samples.png", dpi=150); plt.show()

# %% [markdown]
# ## 3. Gradio 데모

# %%
import gradio as gr

def run(mode, canvas, upload, prompt, lora_scale, cn_scale, steps, seed):
    if mode == "손그림":
        if to_pil(canvas) is None:
            raise gr.Error("캔버스에 그림을 그려 주세요.")
        try:
            ctrl = sketch_to_control(canvas)
        except ValueError:
            raise gr.Error("캔버스에 그림을 그려 주세요.")
    else:
        if upload is None:
            raise gr.Error("이미지를 업로드해 주세요.")
        ctrl = photo_to_control(upload)
    base = generate(ctrl, prompt, 0.0, cn_scale, steps, seed)
    styled = generate(ctrl, prompt, lora_scale, cn_scale, steps, seed)
    return [(ctrl, "control (scribble)"), (base, "LoRA 없음"), (styled, f"LoRA {lora_scale}")]

with gr.Blocks(title="Sketch → Style") as demo:
    gr.Markdown("## ✏️ 스케치 → 화풍 이미지 (SD1.5 + ControlNet + LoRA)")
    with gr.Row():
        with gr.Column():
            mode = gr.Radio(["손그림", "사진/그림 업로드"], value="손그림", label="입력 방식")
            canvas = gr.Sketchpad(label="여기에 그리세요", type="pil")
            upload = gr.Image(label="업로드 (HED 로 선 추출)", type="pil")
            prompt = gr.Textbox(value="a tiger under a pine tree", label="내용 프롬프트 (영어)")
            lora_scale = gr.Slider(0, 1.5, 1.0, step=0.1, label="LoRA 강도 (화풍)")
            cn_scale = gr.Slider(0, 2.0, 1.0, step=0.1, label="ControlNet 강도 (구도)")
            steps = gr.Slider(10, 50, 25, step=1, label="steps")
            seed = gr.Number(42, label="seed", precision=0)
            btn = gr.Button("생성", variant="primary")
        out = gr.Gallery(label="결과", columns=3, height=420)
    btn.click(run, [mode, canvas, upload, prompt, lora_scale, cn_scale, steps, seed], out)

demo.queue().launch(share=True, debug=True)
