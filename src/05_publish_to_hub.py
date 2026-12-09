# %% [markdown]
# # 05. 제출용 공개: HuggingFace 데이터셋 카드 + LoRA 모델 카드
#
# 과제 규칙의 "HuggingFace card / GitHub repo 링크"와 "데이터셋 경로(발표자료에 포함)"를 만족시키기 위해,
# 직접 만든 데이터셋과 학습한 LoRA 를 HuggingFace Hub 에 올리고 카드(README)를 자동으로 작성합니다.
#
# 준비: https://huggingface.co/settings/tokens 에서 **Write** 권한 토큰 생성 →
# 코랩 왼쪽 🔑(보안 비밀) 에 이름 `HF_TOKEN` 으로 저장하고 "노트북 액세스" 를 켜세요.

# %%
from google.colab import drive, userdata
drive.mount('/content/drive')
BASE = "/content/drive/MyDrive/sketch2style"
!pip -q install "datasets==5.2.0" "huggingface_hub==2.6.0"   # 02 와 같은 검증된 버전 조합
import sys, os, importlib.metadata as _md
_stale = [m for m in ("datasets", "huggingface_hub")
          if m in sys.modules and getattr(sys.modules[m], "__version__", None) != _md.version(m)]
if _stale:
    # 옛 버전이 이미 메모리에 올라와 있으면 새 버전 파일과 섞여 ImportError 가 납니다 → 세션 자동 재시작
    print("메모리에 옛 버전이 남아 있어 세션을 재시작합니다:", _stale, "→ 재시작 후 이 셀부터 다시 실행하세요.")
    os.kill(os.getpid(), 9)

# %%
import os, glob, json
import pandas as pd
from huggingface_hub import HfApi, login
try:
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception as e:
    raise RuntimeError("코랩 왼쪽 🔑(보안 비밀)에 이름 HF_TOKEN 으로 토큰을 저장하고 '노트북 액세스'를 켠 뒤 다시 실행하세요.") from e
login(token=HF_TOKEN)
api = HfApi()
HF_USER = api.whoami()["name"]

STYLE_TRIGGER = "joseon painting style"
DATASET_REPO = f"{HF_USER}/sketch2style-joseon"          # 데이터셋 경로 (발표자료에 기재)
_loras = sorted(glob.glob(f"{BASE}/outputs/lora_*/pytorch_lora_weights.safetensors"), key=os.path.getmtime)
LORA_DIR = os.path.dirname(_loras[-1]) if _loras else None      # 아직 학습 전이면 데이터셋만 올림
LORA_NAME = os.path.basename(LORA_DIR) if LORA_DIR else "lora-r16"
MODEL_REPO = f"{HF_USER}/sd15-{LORA_NAME.replace('_', '-')}-joseon"
if LORA_DIR is None:
    print("학습된 LoRA 가 아직 없어 데이터셋만 업로드합니다 (02 학습 후 다시 실행하면 모델도 올라감).")
GITHUB_URL = "https://github.com/ljlj-111/sketch2style"    # 깃허브에 올린 뒤 수정
PRIVATE = False      # 채점자가 볼 수 있어야 하므로 공개(False) 권장
print(DATASET_REPO, MODEL_REPO, LORA_DIR)

# %% [markdown]
# ## 1. 데이터셋 업로드 (image, sketch, text 3열 / train·test split)

# %%
from datasets import Dataset, DatasetDict, Image as HFImage

PROC, SKETCH = f"{BASE}/data/processed", f"{BASE}/data/sketch"
def build(split):
    rows = [json.loads(l) for l in open(f"{PROC}/{split}/metadata.jsonl", encoding="utf-8")]
    return Dataset.from_dict({
        "image": [f"{PROC}/{split}/{r['file_name']}" for r in rows],
        "sketch": [f"{SKETCH}/{split}/{r['file_name'].replace('.jpg', '.png')}" for r in rows],
        "text": [r["text"] for r in rows],
        "file_name": [r["file_name"] for r in rows],
    }).cast_column("image", HFImage()).cast_column("sketch", HFImage())

ds = DatasetDict({"train": build("train"), "test": build("test")})
print(ds)
ds.push_to_hub(DATASET_REPO, private=PRIVATE)

# 출처·라이선스 / 캡션 원본도 함께 업로드
for f in ["sources.csv", "captions.csv", "tile_sources.json"]:
    p = f"{BASE}/data/{f}"
    if os.path.exists(p):
        api.upload_file(path_or_fileobj=p, path_in_repo=f, repo_id=DATASET_REPO, repo_type="dataset")

# %% [markdown]
# ## 2. 데이터셋 카드 (README.md) 작성
# 원본은 퍼블릭 도메인/CC 라이선스가 섞여 있으므로 파일별 라이선스를 `sources.csv` 로 명시합니다.

# %%
src = pd.read_csv(f"{BASE}/data/sources.csv") if os.path.exists(f"{BASE}/data/sources.csv") else pd.DataFrame()
lic_table = src["license"].value_counts().to_string() if "license" in src else "직접 수집 (sources.csv 참고)"
n_tr, n_te = len(ds["train"]), len(ds["test"])
card = f"""---
license: other
license_name: mixed-public-domain-and-cc
task_categories:
- text-to-image
- image-to-image
tags:
- controlnet
- lora
- sketch-to-image
- korean-painting
- joseon
size_categories:
- n<1K
---

# Sketch2Style Joseon Painting Dataset

조선 시대 한국 회화(민화·책가도·문자도·풍속화·산수화) 이미지와 자동 캡션, HED 스케치로 이루어진 소규모 쌍 데이터셋입니다.
시각지능학습 기말 프로젝트에서 Stable Diffusion 1.5 화풍 LoRA 학습과 pix2pix 베이스라인 학습에 사용했습니다.

## 구성
| split | 장수 |
|---|---|
| train | {n_tr} |
| test | {n_te} |

| 열 | 설명 |
|---|---|
| `image` | 512×512 화풍 이미지 (중앙 크롭) |
| `sketch` | HED scribble 로 추출한 선 그림 (흰 선 / 검은 배경), ControlNet·pix2pix 입력 |
| `text` | BLIP-large 자동 캡션 + 수동 수정, 앞에 트리거 `{STYLE_TRIGGER}` |

## 구축 과정
1. Wikimedia Commons 한국 회화 카테고리 8개(퍼블릭 도메인 / CC0 / CC BY(-SA), 노출 장면이 있는 그림은 제외)와 클리블랜드 미술관 Open Access(CC0) 한국 회화를 API 로 수집, 파일별 출처·작가·라이선스를 `sources.csv` 에 기록
2. EXIF 회전 보정, 짧은 변 384px 미만 제거, perceptual hash 로 중복 제거, 512×512 크롭 (병풍·두루마리 등 긴 그림은 최대 4장으로 분할)
3. 원본 그림 단위 9:1 train/test 분할 (seed 42, 조각 간 데이터 누수 방지)
4. [BLIP-large](https://huggingface.co/Salesforce/blip-image-captioning-large) 자동 캡션 → 사람이 검수·수정 (`captions.csv`)
5. [controlnet_aux](https://github.com/huggingface/controlnet_aux) HED(scribble) 로 스케치 생성

## 라이선스
원본 이미지마다 라이선스가 다릅니다. 분포:
```
{lic_table}
```
재사용 시 `sources.csv` 의 작가·라이선스 표기를 따라 주세요. CC BY-SA 이미지는 같은 조건으로만 재배포할 수 있습니다.

## 관련 링크
- 학습한 LoRA: https://huggingface.co/{MODEL_REPO}
- 코드: {GITHUB_URL}
"""
api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=DATASET_REPO, repo_type="dataset")
print("데이터셋:", f"https://huggingface.co/datasets/{DATASET_REPO}")

# %% [markdown]
# ## 3. LoRA 모델 업로드 + 모델 카드

# %%
metrics = f"{BASE}/outputs/eval/metrics.csv"
def _md(df):
    try: return df.to_markdown(index=False)          # tabulate 필요
    except ImportError: return "```\n" + df.to_string(index=False) + "\n```"
metrics_md = _md(pd.read_csv(metrics)) if os.path.exists(metrics) else "(04 노트북 실행 후 채워짐)"
if LORA_DIR:
    api.create_repo(MODEL_REPO, private=PRIVATE, exist_ok=True)
    api.upload_file(path_or_fileobj=f"{LORA_DIR}/pytorch_lora_weights.safetensors",
                    path_in_repo="pytorch_lora_weights.safetensors", repo_id=MODEL_REPO)
    for f in glob.glob(f"{BASE}/outputs/figures/*.png"):
        api.upload_file(path_or_fileobj=f, path_in_repo=f"figures/{os.path.basename(f)}", repo_id=MODEL_REPO)
    if os.path.exists(metrics):
        api.upload_file(path_or_fileobj=metrics, path_in_repo="metrics.csv", repo_id=MODEL_REPO)

mcard = f"""---
base_model: stable-diffusion-v1-5/stable-diffusion-v1-5
library_name: diffusers
license: creativeml-openrail-m
tags:
- lora
- text-to-image
- controlnet
- stable-diffusion
datasets:
- {DATASET_REPO}
instance_prompt: {STYLE_TRIGGER}
---

# SD1.5 Joseon Painting Style LoRA (Sketch2Style)

[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) 에 조선 시대 한국 회화 화풍을 학습시킨 LoRA 입니다.
[ControlNet scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble) 과 함께 쓰면 손 스케치를 조선 회화풍 그림으로 바꿀 수 있습니다.

- 학습 데이터: [{DATASET_REPO}](https://huggingface.co/datasets/{DATASET_REPO})
- 학습 스크립트: [diffusers v0.43.0 train_text_to_image_lora.py](https://github.com/huggingface/diffusers/tree/v0.43.0/examples/text_to_image)
- 설정: `{LORA_NAME}`, lr 1e-4 cosine, 512px, fp16, 유효 배치 4, Colab GPU
- 코드: {GITHUB_URL}

## 사용법
```python
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
cn = ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_scribble", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn, torch_dtype=torch.float16).to("cuda")
pipe.load_lora_weights("{MODEL_REPO}")
image = pipe("{STYLE_TRIGGER}, a tiger under a pine tree", image=sketch).images[0]  # sketch: 흰 선/검은 배경
```

## 평가 (테스트셋)
{metrics_md}

KID 는 ×1000, 테스트 표본이 적어 FID 는 참고용입니다.
"""
if LORA_DIR:
    api.upload_file(path_or_fileobj=mcard.encode(), path_in_repo="README.md", repo_id=MODEL_REPO)
    print("모델:", f"https://huggingface.co/{MODEL_REPO}")

# %% [markdown]
# ## 4. 발표자료에 넣을 링크

# %%
print(f"""[제출 링크]
코드 (GitHub)      : {GITHUB_URL}
데이터셋 (HF)      : https://huggingface.co/datasets/{DATASET_REPO}
학습 모델 (HF)     : https://huggingface.co/{MODEL_REPO}
사용 foundation 모델: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
                    https://huggingface.co/lllyasviel/control_v11p_sd15_scribble
""")
