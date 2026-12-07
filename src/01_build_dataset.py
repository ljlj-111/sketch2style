# %% [markdown]
# # 01. 데이터셋 구축: 화풍 이미지 → (이미지, 캡션, 스케치) 쌍
#
# **런타임 > 런타임 유형 변경 > T4 GPU** 를 먼저 선택하세요.
#
# 이 노트북이 하는 일
# 1. Google Drive의 `raw/` 폴더에 모아 둔 원본 화풍 이미지를 정리합니다 (EXIF 회전 보정, 저해상도 제거, 중복 제거, 512×512 크롭).
# 2. train / test 를 9:1 로 나눕니다.
# 3. BLIP 으로 자동 캡션을 만들고, 화풍 트리거 단어를 붙입니다. CSV 로 내보내 사람이 고친 뒤 다시 반영할 수 있습니다.
# 4. HED(scribble) 로 각 이미지의 스케치를 추출해 ControlNet·pix2pix 용 쌍 데이터를 만듭니다.
#
# 결과 폴더 구조 (diffusers `imagefolder` 형식)
# ```
# sketch2style/data/
#   raw/                 ← 직접 수집한 원본 (여기에 업로드)
#   sources.csv          ← 출처·라이선스 기록 (발표자료용)
#   processed/train/     ← 512px 이미지 + metadata.jsonl
#   processed/test/
#   sketch/train/, sketch/test/   ← 같은 파일명의 스케치 (흰 선, 검은 배경)
# ```

# %% [markdown]
# ## 0. 설정

# %%
from google.colab import drive
drive.mount('/content/drive')

import os
BASE = "/content/drive/MyDrive/sketch2style"      # 프로젝트 루트 (Drive)
STYLE_TRIGGER = "minhwa style"                     # 화풍 트리거 단어. 화풍을 바꾸면 여기만 수정
RES = 512
TEST_RATIO = 0.1
SEED = 42

RAW = f"{BASE}/data/raw"
PROC = f"{BASE}/data/processed"
SKETCH = f"{BASE}/data/sketch"
for d in [RAW, f"{PROC}/train", f"{PROC}/test", f"{SKETCH}/train", f"{SKETCH}/test"]:
    os.makedirs(d, exist_ok=True)
print("원본 이미지 수:", len([f for f in os.listdir(RAW) if not f.startswith('.')]))

# %%
!pip -q install controlnet_aux imagehash

# %% [markdown]
# ## 1. 원본 수집: Wikimedia Commons 자동 수집 (+ 직접 모은 그림 추가 가능)
#
# - 저작권 문제가 없도록 **Wikimedia Commons** 의 퍼블릭 도메인 / CC 라이선스 이미지만 API 로 내려받고, 각 파일의 작가·라이선스·원본 URL 을 `sources.csv` 에 자동 기록합니다.
# - 직접 그린 그림이나 공공누리 이미지를 더 넣고 싶으면 `data/raw/` 에 파일을 넣고 `sources.csv` 에 한 줄 추가하면 됩니다.
# - 다른 화풍을 쓰려면 `CATEGORIES` 만 바꾸세요 (예: `Category:Ukiyo-e`, `Category:Watercolor paintings`).
# - Commons API: https://commons.wikimedia.org/w/api.php

# %%
import requests, csv, time, re, os
CATEGORIES = ["Category:Minhwa", "Category:Chaekgeori", "Category:Korean tiger paintings"]
SUBCAT_DEPTH = 1          # 하위 카테고리를 몇 단계까지 따라갈지
MAX_IMAGES = 400
OK_LICENSE = re.compile(r"(public domain|pd|cc0|cc[ -]by)", re.I)   # CC BY / BY-SA / CC0 / PD 만 허용
API = "https://commons.wikimedia.org/w/api.php"
S = requests.Session(); S.headers["User-Agent"] = "sketch2style-course-project/1.0 (educational use)"

def members(cat, cmtype):
    params = {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": cmtype,
              "cmlimit": 500, "format": "json"}
    while True:
        r = S.get(API, params=params, timeout=30).json()
        yield from r.get("query", {}).get("categorymembers", [])
        if "continue" not in r: break
        params.update(r["continue"])

def all_files(cats, depth):
    seen_c, files, frontier = set(), {}, list(cats)
    for _ in range(depth + 1):
        nxt = []
        for c in frontier:
            if c in seen_c: continue
            seen_c.add(c)
            for m in members(c, "file"): files[m["title"]] = c
            nxt += [m["title"] for m in members(c, "subcat")]
        frontier = nxt
    return files

def strip_html(x): return re.sub(r"<[^>]+>", "", x or "").strip()

titles = all_files(CATEGORIES, SUBCAT_DEPTH)
print("후보 파일 수:", len(titles))

SRC_CSV = f"{BASE}/data/sources.csv"
done = set()
if os.path.exists(SRC_CSV):
    done = {r["file_name"] for r in csv.DictReader(open(SRC_CSV, encoding="utf-8"))}
fout = open(SRC_CSV, "a", newline="", encoding="utf-8"); w = csv.writer(fout)
if not done: w.writerow(["file_name", "source_url", "license", "artist", "category"])

tlist, n_ok, skipped = sorted(titles), len(done), {"license": 0, "format": 0, "error": 0}
for i in range(0, len(tlist), 50):
    if n_ok >= MAX_IMAGES: break
    batch = tlist[i:i + 50]
    r = S.get(API, params={"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                           "iiprop": "url|extmetadata|mime", "iiurlwidth": 1024, "format": "json"}, timeout=60).json()
    for page in r.get("query", {}).get("pages", {}).values():
        if n_ok >= MAX_IMAGES: break
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if info.get("mime") not in ("image/jpeg", "image/png"): skipped["format"] += 1; continue
        if not OK_LICENSE.search(lic): skipped["license"] += 1; continue
        fn = f"commons_{page['pageid']}.jpg"
        if fn in done: continue
        try:
            img = S.get(info.get("thumburl") or info["url"], timeout=60).content
            open(f"{RAW}/{fn}", "wb").write(img)
        except Exception as e:
            skipped["error"] += 1; continue
        w.writerow([fn, info.get("descriptionurl", ""), lic, strip_html(meta.get("Artist", {}).get("value", ""))[:100],
                    titles[page["title"]]])
        done.add(fn); n_ok += 1
    time.sleep(1)                       # API 예의상 대기
fout.close()
print(f"수집 완료: {n_ok}장, 제외 {skipped}")
print("raw 폴더 파일 수:", len(os.listdir(RAW)))

# %% [markdown]
# ## 2. 정제: EXIF 보정 → 저해상도 제거 → 중복 제거 → 512 크롭 → train/test 분할

# %%
import random, json
from PIL import Image, ImageOps
import imagehash

MIN_SIDE = 384          # 이보다 작은 이미지는 버림
HASH_DIST = 4           # perceptual hash 거리가 이 이하면 중복으로 간주

def load_rgb(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")

def center_square(img, res=RES):
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((res, res), Image.LANCZOS)

kept, hashes, log = [], [], {"unreadable": 0, "too_small": 0, "duplicate": 0}
for fn in sorted(os.listdir(RAW)):
    if fn.startswith('.'):
        continue
    try:
        img = load_rgb(os.path.join(RAW, fn))
    except Exception as e:
        log["unreadable"] += 1; print("읽기 실패:", fn, e); continue
    if min(img.size) < MIN_SIDE:
        log["too_small"] += 1; continue
    h = imagehash.phash(img)
    if any(h - h2 <= HASH_DIST for h2 in hashes):
        log["duplicate"] += 1; continue
    hashes.append(h)
    kept.append((fn, center_square(img)))

random.Random(SEED).shuffle(kept)
n_test = max(1, int(len(kept) * TEST_RATIO))
splits = {"test": kept[:n_test], "train": kept[n_test:]}
for split, items in splits.items():
    for i, (fn, img) in enumerate(items):
        img.save(f"{PROC}/{split}/{split}_{i:04d}.jpg", quality=95)
print("제거 통계:", log)
print({k: len(v) for k, v in splits.items()})

# %% [markdown]
# ## 3. 자동 캡션 (BLIP-large) + 트리거 단어
# 모델 카드: https://huggingface.co/Salesforce/blip-image-captioning-large

# %%
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
blip = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-large", torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

@torch.no_grad()
def caption(img):
    # "a painting of" 로 시작하게 유도하면 그림 이미지에서 캡션이 안정적임
    inputs = proc(img, "a painting of", return_tensors="pt").to(device, blip.dtype)
    out = blip.generate(**inputs, max_new_tokens=40, num_beams=3)
    return proc.decode(out[0], skip_special_tokens=True).strip()

rows = []
for split in ["train", "test"]:
    for fn in sorted(os.listdir(f"{PROC}/{split}")):
        if fn.endswith(".jpg"):
            c = caption(Image.open(f"{PROC}/{split}/{fn}").convert("RGB"))
            rows.append({"split": split, "file_name": fn, "blip": c})
print(len(rows), "개 캡션 생성. 예시:", rows[:3])

del blip; torch.cuda.empty_cache()

# %% [markdown]
# ### 3-1. 캡션 CSV 저장 → (선택) 사람이 수정 → metadata.jsonl 생성
# `captions.csv` 의 `text` 열을 Google Sheets 등에서 고친 뒤 다음 셀을 다시 실행하면 반영됩니다.
# 캡션을 몇 개 고쳤는지, 어떤 오류가 많았는지(예: 호랑이를 "고양이"로 인식)를 발표에 넣으면 좋습니다.

# %%
import pandas as pd
CAP_CSV = f"{BASE}/data/captions.csv"
if not os.path.exists(CAP_CSV):
    df = pd.DataFrame(rows)
    df["text"] = STYLE_TRIGGER + ", " + df["blip"]
    df.to_csv(CAP_CSV, index=False, encoding="utf-8-sig")
    print("저장:", CAP_CSV)
else:
    print("기존 captions.csv 를 사용합니다 (수정본 유지). 새로 만들려면 파일을 지우고 다시 실행하세요.")

# %%
df = pd.read_csv(CAP_CSV)
for split in ["train", "test"]:
    sub = df[df.split == split]
    with open(f"{PROC}/{split}/metadata.jsonl", "w", encoding="utf-8") as f:
        for _, r in sub.iterrows():
            text = str(r.text)
            if STYLE_TRIGGER not in text:          # 수정하다 트리거를 지운 경우 복구
                text = f"{STYLE_TRIGGER}, {text}"
            f.write(json.dumps({"file_name": r.file_name, "text": text}, ensure_ascii=False) + "\n")
    print(split, len(sub), "줄 → metadata.jsonl")

# %% [markdown]
# ## 4. 스케치 추출 (HED scribble) → ControlNet / pix2pix 입력
# controlnet_aux: https://github.com/huggingface/controlnet_aux

# %%
from controlnet_aux import HEDdetector
hed = HEDdetector.from_pretrained("lllyasviel/Annotators")

for split in ["train", "test"]:
    for fn in sorted(os.listdir(f"{PROC}/{split}")):
        if not fn.endswith(".jpg"):
            continue
        img = Image.open(f"{PROC}/{split}/{fn}").convert("RGB")
        sk = hed(img, scribble=True).convert("RGB").resize((RES, RES))   # 흰 선 / 검은 배경
        sk.save(f"{SKETCH}/{split}/{fn.replace('.jpg', '.png')}")
print("스케치 추출 완료")

# %% [markdown]
# ## 5. 미리보기 & 통계 (발표자료용 그림 저장)

# %%
import matplotlib.pyplot as plt
files = sorted(f for f in os.listdir(f"{PROC}/train") if f.endswith(".jpg"))[:6]
meta = {json.loads(l)["file_name"]: json.loads(l)["text"] for l in open(f"{PROC}/train/metadata.jsonl", encoding="utf-8")}
fig, ax = plt.subplots(2, len(files), figsize=(3 * len(files), 6.5))
for i, fn in enumerate(files):
    ax[0, i].imshow(Image.open(f"{PROC}/train/{fn}")); ax[0, i].axis("off")
    ax[0, i].set_title(meta[fn][:40] + "…", fontsize=7)
    ax[1, i].imshow(Image.open(f"{SKETCH}/train/{fn.replace('.jpg', '.png')}")); ax[1, i].axis("off")
plt.tight_layout()
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
plt.savefig(f"{BASE}/outputs/figures/dataset_samples.png", dpi=150)
plt.show()

lens = df["text"].str.split().str.len()
print(f"train {sum(df.split=='train')}장 / test {sum(df.split=='test')}장, 캡션 평균 {lens.mean():.1f} 단어")
