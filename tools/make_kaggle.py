"""Build the Kaggle notebooks from the Colab sources.

  src/kaggle_train_all.py : 01 -> 02 -> 04 -> 05 in one Kaggle session (designed for "Save & Run All")
  src/kaggle_demo.py      : 03 demo, pulling the trained LoRA and test sketches from HuggingFace

Usage (repo root):  python3 tools/make_kaggle.py && python3 tools/py2nb.py . src/kaggle_*.py
"""
import re, pathlib

SETUP = '''# %%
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
'''

TRAIN_HEADER = '''# %% [markdown]
# # Sketch2Style 전체 실행 (Kaggle): 01 데이터 → 02 LoRA 학습 → 04 pix2pix·평가 → 05 HuggingFace 업로드
#
# Colab 무료 GPU 가 잡히지 않을 때 쓰는 Kaggle 버전입니다. 내용은 Colab 노트북 01·02·04·05 와 같고, 저장 위치만 `/kaggle/working/sketch2style` 입니다.
# 데모(03)는 셀이 끝나지 않는 구조라 별도 노트북 `kaggle_demo.ipynb` 로 분리했습니다.
#
# ### 처음 한 번 준비
# 1. https://www.kaggle.com 가입 → 오른쪽 위 프로필 → Settings → **Phone verification** (GPU·인터넷 사용 조건)
# 2. https://huggingface.co/settings/tokens 에서 **Write** 토큰 만들기
# 3. Kaggle → **Create → New Notebook** → 메뉴 **File → Import Notebook** → **Link** 칸에 아래 주소 붙여넣기 → Import
#    `https://raw.githubusercontent.com/ljlj-111/sketch2style/main/kaggle_train_all.ipynb`
#    (안 되면 GitHub 에서 이 .ipynb 파일을 내려받아 **File** 탭으로 업로드)
# 4. 오른쪽 패널 **Session options**: Accelerator = **GPU T4 x2**, Internet = **On**, Persistence = Files only
# 5. 위 메뉴 **Add-ons → Secrets → Add Secret**: Label `HF_TOKEN`, Value = 2번 토큰 → 저장 후 이 노트북에 **체크**
#
# ### 실행 (약 3~3.5시간)
# - 권장: 오른쪽 위 **Save Version → Save & Run All (Commit)**. 브라우저를 닫아도 서버에서 끝까지 돌고, 결과(그림·점수표·LoRA)가 버전 Output 에 저장됩니다. 진행 상황은 Your Work → 이 노트북 → Logs 에서 봅니다.
# - 또는 화면에서 **Run All** (탭을 열어 두어야 하며 오래 비워 두면 세션이 끊길 수 있음).
# - 끝나면 LoRA·그림·점수표가 HuggingFace 모델 저장소에도 올라가니, 그다음 `kaggle_demo.ipynb` 로 데모를 녹화하세요.
'''

DEMO_HEADER = '''# %% [markdown]
# # Sketch2Style 데모 (Kaggle) — 03 노트북의 Kaggle 버전
#
# `kaggle_train_all` 실행이 끝난 뒤 사용합니다. HuggingFace 에 올라간 LoRA 와 테스트 스케치를 내려받아 Gradio 데모를 띄웁니다.
#
# 준비: File → Import Notebook → Link 에 `https://raw.githubusercontent.com/ljlj-111/sketch2style/main/kaggle_demo.ipynb` → Session options 에서 **GPU T4 x2, Internet On** → Add-ons → Secrets 에서 `HF_TOKEN` 체크.
# 실행: **Run All** (화면에서 직접 실행). 마지막 셀에 나오는 `https://….gradio.live` 링크를 열어 데모를 녹화하고, 끝나면 셀을 정지하세요. 마지막 셀은 계속 실행 중인 것이 정상입니다.
'''

DEMO_FETCH = '''# %% [markdown]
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
'''


def cells(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^(# %%.*)$", text, flags=re.M)
    return list(zip(parts[1::2], parts[2::2]))


def adapt(body):
    keep = [l for l in body.split("\n")
            if "google.colab" not in l and "drive.mount" not in l and not l.startswith("BASE = ")]
    return replace_text("\n".join(keep))


def replace_text(body):
    for a, b in [("%cd /content", "%cd /tmp"),
                 ("/content/diffusers", "/tmp/diffusers"),
                 ('TRAIN_DIR = "/content/train_local"', 'TRAIN_DIR = "/tmp/train_local"'),
                 ('login(token=userdata.get("HF_TOKEN"))', "login(token=HF_TOKEN)"),
                 ("%load_ext tensorboard", "# %load_ext tensorboard   (Kaggle 에서는 생략: 학습 로그는 위 셀 출력으로 확인)"),
                 ("%tensorboard --logdir", "# %tensorboard --logdir"),
                 ("런타임 > 런타임 유형 변경 > T4 GPU 를 선택", "Session options 에서 GPU 를 선택"),
                 ("Drive 의 data/raw/", "/kaggle/working/sketch2style/data/raw/"),
                 ("Drive 는 읽기가 느려서 로컬 디스크로 복사해 학습", "학습용 로컬 복사본"),
                 ("MyDrive/sketch2style/data/", "/kaggle/working/sketch2style/data/"),
                 ("이 단계부터는 위 결과가 Drive 에 저장돼 있으니, 중간에 GPU 런타임으로 바꿔도 **0번 설정 셀 2개 실행 후 여기부터** 이어서 하면 됩니다.", ""),
                 ("500 step 마다 Drive 에 저장합니다. **코랩 연결이 끊겨도 같은 셀을 다시 실행하면 `--resume_from_checkpoint latest` 로 이어서 학습**합니다.", "500 step 마다 체크포인트를 저장합니다 (같은 세션에서 셀을 다시 실행하면 이어서 학습)."),
                 ("코랩 끊김 대비 이어 학습", "중단 시 이어 학습"),
                 ("Drive 읽기가 느리므로 처음에 한 번만", "처음에 한 번만"),
                 ("코랩 왼쪽 🔑(보안 비밀) 에 이름 `HF_TOKEN` 으로 저장하고 \"노트북 액세스\" 를 켜세요.", "Kaggle Add-ons → Secrets 에 `HF_TOKEN` 으로 저장하고 이 노트북에 연결하세요 (맨 위 설정 셀에서 이미 로그인됨)."),
                 ("유효 배치 4, Colab T4", "유효 배치 4, T4 GPU"),
                 ("# 런타임은 **T4 GPU**.", "# GPU: **T4**.")]:
        body = body.replace(a, b)
    return body


def assemble(header, parts, extra=None):
    out = [header, SETUP]
    if extra:
        out.append(extra)
    for title, path in parts:
        out.append(f"# %% [markdown]\n# ---\n# # ▶ {title}\n")
        for tag, body in cells(path):
            if "[markdown]" in tag:
                stripped = body.lstrip("\n")
                if stripped.startswith("# # "):           # drop the notebook's own title line
                    stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
                    if not stripped.strip():
                        continue
                    body = "\n" + stripped
                out.append(tag + replace_text(body))
                continue
            body = adapt(body)
            if body.strip():
                out.append(tag + body)
    return "".join(o if o.endswith("\n") else o + "\n" for o in out)


train = assemble(TRAIN_HEADER, [("01. 데이터셋 구축", "src/01_build_dataset.py"),
                                ("02. 화풍 LoRA 학습", "src/02_train_lora.py"),
                                ("04. pix2pix 베이스라인 + 평가", "src/04_pix2pix_baseline_and_eval.py"),
                                ("05. HuggingFace 업로드", "src/05_publish_to_hub.py")])
demo = assemble(DEMO_HEADER, [("03. 데모", "src/03_demo_controlnet.py")], extra=DEMO_FETCH)
pathlib.Path("src/kaggle_train_all.py").write_text(train, encoding="utf-8")
pathlib.Path("src/kaggle_demo.py").write_text(demo, encoding="utf-8")
print("wrote src/kaggle_train_all.py, src/kaggle_demo.py")
