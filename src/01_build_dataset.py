# %% [markdown]
# # 01. 데이터셋 구축: 조선 회화 이미지 → (이미지, 캡션, 스케치) 쌍
#
# GPU 없이도 실행됩니다 (GPU 가 있으면 캡션·스케치 단계가 더 빠름). 전체 소요: CPU 약 30~40분, GPU 약 15분.
#
# 이 노트북이 하는 일
# 1. **수집**: Wikimedia Commons 의 한국 전통 회화 카테고리(민화·책가도·풍속화·산수화 등)와 클리블랜드 미술관 Open Access(CC0) 한국 회화를 API 로 내려받고, 파일별 출처·작가·라이선스를 `sources.csv` 에 기록합니다.
# 2. **정제**: EXIF 보정, 저해상도 제거, 중복 제거, 512×512 크롭 (병풍·두루마리처럼 긴 그림은 여러 장으로 나눠 자름), train/test 9:1 분할
# 3. **캡션**: BLIP 자동 캡션 + 화풍 트리거 단어. CSV 로 내보내 사람이 고친 뒤 다시 반영 가능
# 4. **스케치**: HED(scribble) 로 각 이미지의 선 그림을 추출해 ControlNet·pix2pix 용 쌍 데이터 생성
#
# 결과 폴더 구조 (diffusers `imagefolder` 형식)
# ```
# MyDrive/sketch2style/data/
#   raw/                 ← 수집한 원본 (직접 모은 그림도 넣을 수 있음)
#   sources.csv          ← 출처·라이선스 기록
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
STYLE_TRIGGER = "joseon painting style"            # 화풍 트리거 단어 (02~05 노트북과 같아야 함)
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
# ## 1. 원본 수집
# ### 1-0. 다운로드 도구
# - 여러 장을 **동시에(병렬)** 받고, 요청마다 시간 제한을 둡니다.
# - 서버가 막거나 오류 페이지를 주면 **오래 재시도하지 않고 바로 건너뜁니다.** 같은 출처에서 연속으로 실패하면 그 출처를 중단하고 원인(HTTP 상태 등)을 출력합니다.
# - 출처마다 최대 실행 시간(`TIME_BUDGET`)이 있어 셀이 끝없이 돌지 않습니다.
# - 다시 실행하면 이미 받은 파일은 건너뜁니다.

# %%
import requests, csv, time, re, io, json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
from tqdm.auto import tqdm

# Wikimedia 는 연락처가 들어간 User-Agent 를 요구합니다 (없으면 403/429 로 막힘).
CONTACT = "https://github.com/ljlj-111/sketch2style"
UA = f"sketch2style-course-project/1.1 ({CONTACT}) python-requests/{requests.__version__}"
TIME_BUDGET = 15 * 60        # 출처 하나당 최대 15분
MAX_CONSEC_FAIL = 25         # 연속 실패가 이만큼이면 그 출처 중단

S = requests.Session(); S.headers["User-Agent"] = UA
adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
S.mount("https://", adapter)

SRC_CSV = f"{BASE}/data/sources.csv"
HEADER = ["file_name", "source_url", "license", "artist", "category"]
# 노출 장면이 있는 그림은 제외 (Kaggle 자동 검토에서 NSFW 로 오탐되어 계정이 정지된 적 있음)
EXCLUDE = re.compile(r"hyewon|shin yun-?bok|sin yun-?bok|신윤복|혜원|chunhwa|춘화|erotic|nude|bath", re.I)

def is_image(path_or_bytes):
    try:
        Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes).verify()
        return True
    except Exception:
        return False

def fetch_image(urls):
    """(이미지 bytes, 실패이유) 반환. 각 URL 최대 2번, 429 는 최대 10초만 기다림."""
    reason = "no_url"
    for u in urls:
        if not u: continue
        for attempt in range(2):
            try:
                r = S.get(u, timeout=(10, 40))
            except requests.RequestException as e:
                reason = f"network:{type(e).__name__}"; continue
            if r.status_code == 429 and attempt == 0:
                time.sleep(min(int(r.headers.get("Retry-After", "5") or 5), 10)); continue
            ctype = r.headers.get("content-type", "")
            if r.status_code != 200:
                reason = f"http_{r.status_code}"; break
            if not ctype.startswith("image/"):
                reason = f"not_image:{ctype.split(';')[0]}"; break
            if not is_image(r.content):
                reason = "broken_image"; break
            return r.content, None
    return None, reason

# sources.csv 정리: 깨진 파일 제거, 목록에 없는 파일도 검사
good_rows, removed = [], 0
if os.path.exists(SRC_CSV):
    for r in csv.DictReader(open(SRC_CSV, encoding="utf-8")):
        p = f"{RAW}/{r['file_name']}"
        if EXCLUDE.search(f"{r['artist']} {r['category']}"):
            removed += 1
            if os.path.exists(p): os.remove(p)
        elif os.path.exists(p) and is_image(p): good_rows.append(r)
        else:
            removed += 1
            if os.path.exists(p): os.remove(p)
listed = {r["file_name"] for r in good_rows}
for fn in os.listdir(RAW):
    p = f"{RAW}/{fn}"
    if fn not in listed and (fn.startswith(("commons_", "cma_", "met_"))) and not is_image(p):
        os.remove(p); removed += 1
with open(SRC_CSV, "w", newline="", encoding="utf-8") as f:
    w0 = csv.DictWriter(f, fieldnames=HEADER); w0.writeheader(); w0.writerows(good_rows)
done = {r["file_name"] for r in good_rows}
print(f"기존 정상 파일 {len(done)}장 유지, 깨진 파일 {removed}개 정리")

def download_all(records, desc, workers=6, max_new=None):
    """records: dict(file_name, urls, source_url, license, artist, category)"""
    todo = [r for r in records if r["file_name"] not in done]
    if max_new: todo = todo[:max_new]
    stats, first_fail, consec, t0, stopped = Counter(), {}, 0, time.time(), None
    if not todo:
        print(f"[{desc}] 새로 받을 파일 없음"); return stats
    ex = ThreadPoolExecutor(workers)
    futs = {ex.submit(fetch_image, r["urls"]): r for r in todo}
    with open(SRC_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for fut in tqdm(as_completed(futs), total=len(futs), desc=desc):
            r = futs[fut]
            data, why = fut.result()
            if data:
                with open(f"{RAW}/{r['file_name']}", "wb") as out: out.write(data)
                w.writerow([r["file_name"], r["source_url"], r["license"], r["artist"][:100], r["category"]]); f.flush()
                done.add(r["file_name"]); stats["ok"] += 1; consec = 0
            else:
                stats[why] += 1; consec += 1; first_fail.setdefault(why, r["urls"][0])
            if consec >= MAX_CONSEC_FAIL: stopped = f"연속 {consec}회 실패"; break
            if time.time() - t0 > TIME_BUDGET: stopped = "시간 제한 도달"; break
    ex.shutdown(wait=False, cancel_futures=True)
    print(f"[{desc}] 결과: {dict(stats)}" + (f"  ⚠️ 중단: {stopped}" if stopped else ""))
    for why, url in first_fail.items():
        print(f"   실패 예시 ({why}): {url[:120]}")
    return stats

# %% [markdown]
# ### 1-1. Wikimedia Commons (퍼블릭 도메인 / CC0 / CC BY·BY-SA 만)
# 카테고리별 파일 수는 2026-12 기준 확인한 값입니다. 다른 화풍을 쓰려면 `CATEGORIES` 를 바꾸세요.

# %%
CATEGORIES = [
    "Category:Minhwa",                                  # 민화 (~38)
    "Category:Munjado",                                 # 문자도 (~22)
    "Category:Chaekgeori",                              # 책가도 (~41)
    "Category:Paintings from Korea",                    # (~68)
    "Category:Paintings in the National Museum of Korea",  # (~106)
    "Category:Danwon pungsokdo",                        # 단원 풍속도 (~57)
    "Category:Kim Hong-do",                             # (~56)
    "Category:Jeong Seon",                              # 겸재 정선 (~46)
]
SUBCAT_DEPTH = 1
OK_LICENSE = re.compile(r"(public domain|^pd|cc0|cc[ -]by)", re.I)
API = "https://commons.wikimedia.org/w/api.php"

def api_get(params):
    for attempt in range(3):
        try:
            r = S.get(API, params={**params, "format": "json", "maxlag": 5}, timeout=30)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                return r.json()
            print("API 응답 이상:", r.status_code, r.text[:150])
        except requests.RequestException as e:
            print("API 오류:", e)
        time.sleep(3)
    return {}

def subcats(cat):
    d = api_get({"action": "query", "list": "categorymembers", "cmtitle": cat, "cmtype": "subcat", "cmlimit": 500})
    return [m["title"] for m in d.get("query", {}).get("categorymembers", [])]

def files_in(cat):
    params = {"action": "query", "generator": "categorymembers", "gcmtitle": cat, "gcmtype": "file", "gcmlimit": 50,
              "prop": "imageinfo", "iiprop": "url|mime|extmetadata", "iiextmetadatafilter": "LicenseShortName|Artist",
              "iiurlwidth": 1280}
    while True:
        d = api_get(params)
        for p in d.get("query", {}).get("pages", {}).values():
            yield p
        if "continue" not in d: break
        params.update(d["continue"])

cats, frontier = [], list(CATEGORIES)
for _ in range(SUBCAT_DEPTH + 1):
    nxt = []
    for c in frontier:
        if c in cats or EXCLUDE.search(c): continue
        cats.append(c); nxt += subcats(c)
    frontier = nxt
print(f"카테고리 {len(cats)}개 조회")

records, skip, seen = [], Counter(), set()
for c in tqdm(cats, desc="메타데이터"):
    for p in files_in(c):
        if p["pageid"] in seen: continue
        seen.add(p["pageid"])
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if EXCLUDE.search(f"{p.get('title', '')} {meta.get('Artist', {}).get('value', '')}"): skip["excluded"] += 1; continue
        if ii.get("mime") not in ("image/jpeg", "image/png"): skip["format"] += 1; continue
        if not OK_LICENSE.search(lic): skip["license"] += 1; continue
        records.append({"file_name": f"commons_{p['pageid']}.jpg",
                        "urls": [ii.get("thumburl"), ii.get("url")],
                        "source_url": ii.get("descriptionurl", ""), "license": lic,
                        "artist": re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip(),
                        "category": c})
print(f"후보 {len(records)}장 (제외: {dict(skip)})")
download_all(records, "Commons 다운로드", workers=4)
print("raw 폴더 이미지 수:", len(os.listdir(RAW)))

# %% [markdown]
# ### 1-2. 클리블랜드 미술관 Open Access (CC0) 한국 회화
# API 문서: https://openaccess-api.clevelandart.org/ (2026-12 기준 조건에 맞는 작품 약 80점)

# %%
def cleveland_records():
    out, skip_n, total = [], 0, 1
    while skip_n < total:
        try:
            d = S.get("https://openaccess-api.clevelandart.org/api/artworks/",
                      params={"q": "korea", "type": "Painting", "cc0": "", "has_image": 1, "limit": 100, "skip": skip_n},
                      timeout=60).json()
        except Exception as e:
            print("클리블랜드 API 오류:", e); break
        total = d.get("info", {}).get("total", 0)
        for a in d.get("data", []):
            culture = " ".join(a.get("culture") or [])
            web = ((a.get("images") or {}).get("web") or {}).get("url")
            if "Korea" in culture and web and a.get("share_license_status") == "CC0":
                out.append({"file_name": f"cma_{a['id']}.jpg", "urls": [web], "source_url": a.get("url", ""),
                            "license": "CC0", "artist": ", ".join(c.get("description", "") for c in (a.get("creators") or [])),
                            "category": "Cleveland Museum of Art"})
        skip_n += 100
    return out

cma = cleveland_records()
print("클리블랜드 후보:", len(cma))
download_all(cma, "Cleveland 다운로드", workers=6)
print("raw 폴더 이미지 수:", len(os.listdir(RAW)))
print("직접 모은 그림이 있다면 지금 Drive 의 data/raw/ 에 넣고 sources.csv 에 한 줄 추가한 뒤 다음 셀로 가세요.")

# %% [markdown]
# ## 2. 정제: EXIF 보정 → 저해상도 제거 → 중복 제거 → 512 크롭 → train/test 분할
# - 병풍·두루마리처럼 가로세로 비율이 1.5 이상인 그림은 긴 방향으로 최대 4장까지 나눠 자릅니다 (가운데만 자르면 대부분이 버려지므로).
# - train/test 는 **원본 그림 단위**로 나눠, 같은 그림의 조각이 양쪽에 섞이지 않게 합니다 (데이터 누수 방지).

# %%
import random, shutil
from PIL import ImageOps
import imagehash

MIN_SIDE = 384          # 짧은 변이 이보다 작으면 버림
HASH_DIST = 4           # perceptual hash 거리가 이 이하면 중복
SHORT_MAX = 768         # 처리 전에 짧은 변을 이 크기로 먼저 줄임 (속도). 512 크롭에 충분
MAX_TILES = 4
Image.MAX_IMAGE_PIXELS = 300_000_000

def load_rgb(path):
    img = Image.open(path)
    if img.format == "JPEG":
        img.draft("RGB", (SHORT_MAX, SHORT_MAX))   # JPEG 은 디코딩 단계에서 축소 (수십 배 빠름)
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    if min(w, h) > SHORT_MAX:
        k = SHORT_MAX / min(w, h)
        img = img.resize((round(w * k), round(h * k)), Image.BILINEAR)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")

def square_tiles(img, res=RES):
    w, h = img.size
    s, L = min(w, h), max(w, h)
    n = 1 if L / s < 1.5 else min(MAX_TILES, round(L / s))
    starts = [(L - s) // 2] if n == 1 else [round(i * (L - s) / (n - 1)) for i in range(n)]
    tiles = []
    for st in starts:
        box = (st, (h - s) // 2, st + s, (h - s) // 2 + s) if w >= h else ((w - s) // 2, st, (w - s) // 2 + s, st + s)
        tiles.append(img.crop(box).resize((res, res), Image.LANCZOS))
    return tiles

for d in [f"{PROC}/train", f"{PROC}/test", f"{SKETCH}/train", f"{SKETCH}/test"]:
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)

kept, hashes, log = [], [], Counter()
for fn in tqdm(sorted(os.listdir(RAW)), desc="정제"):
    if fn.startswith('.') or fn.lower().endswith((".csv", ".txt")): continue
    try:
        img = load_rgb(os.path.join(RAW, fn))
    except Exception:
        log["unreadable"] += 1; continue
    if min(img.size) < MIN_SIDE:
        log["too_small"] += 1; continue
    h = imagehash.phash(img)
    if any(h - h2 <= HASH_DIST for h2 in hashes):
        log["duplicate"] += 1; continue
    hashes.append(h)
    kept.append((fn, square_tiles(img)))

random.Random(SEED).shuffle(kept)
n_test = max(1, int(len(kept) * TEST_RATIO))
splits = {"test": kept[:n_test], "train": kept[n_test:]}
src_of = {}
for split, items in splits.items():
    i = 0
    for fn, tiles in tqdm(items, desc=f"{split} 저장"):
        for t in tiles:
            name = f"{split}_{i:04d}.jpg"
            t.save(f"{PROC}/{split}/{name}", quality=95); src_of[name] = fn; i += 1
json.dump(src_of, open(f"{BASE}/data/tile_sources.json", "w"))
print("제거 통계:", dict(log))
print({k: f"원본 {len(v)}장 → {sum(len(t) for _, t in v)}장" for k, v in splits.items()})

# %% [markdown]
# ## 3. 자동 캡션 (BLIP) + 트리거 단어
# 모델 카드: https://huggingface.co/Salesforce/blip-image-captioning-large (GPU), https://huggingface.co/Salesforce/blip-image-captioning-base (CPU)
#
# ⏱ 수백 장 기준 GPU 2~3분, CPU 10~20분. 이 단계부터는 위 결과가 Drive 에 저장돼 있으니, 중간에 GPU 런타임으로 바꿔도 **0번 설정 셀 2개 실행 후 여기부터** 이어서 하면 됩니다.

# %%
import os, json, torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
# GPU 면 large, CPU 면 약 3배 빠른 base 모델 사용 (CPU 에서 large 는 수백 장에 1~2시간 걸림)
CAP_MODEL = "Salesforce/blip-image-captioning-large" if device == "cuda" else "Salesforce/blip-image-captioning-base"
print("캡션 모델:", CAP_MODEL, "/", device)
torch.set_num_threads(os.cpu_count() or 2)
proc = BlipProcessor.from_pretrained(CAP_MODEL)
blip = BlipForConditionalGeneration.from_pretrained(
    CAP_MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device).eval()

@torch.no_grad()
def caption(img):
    # "a painting of" 로 시작하게 유도하면 그림 이미지에서 캡션이 안정적임
    inputs = proc(img, "a painting of", return_tensors="pt").to(device, blip.dtype)
    out = blip.generate(**inputs, max_new_tokens=30 if device == "cpu" else 40, num_beams=3 if device == "cuda" else 1)   # CPU 에선 빔 1개로 속도 확보
    return proc.decode(out[0], skip_special_tokens=True).strip()

src_of = json.load(open(f"{BASE}/data/tile_sources.json"))
rows = []
for split in ["train", "test"]:
    for fn in tqdm(sorted(os.listdir(f"{PROC}/{split}")), desc=f"{split} 캡션"):
        if fn.endswith(".jpg"):
            c = caption(Image.open(f"{PROC}/{split}/{fn}").convert("RGB"))
            rows.append({"split": split, "file_name": fn, "src": src_of.get(fn, ""), "blip": c})
print(len(rows), "개 캡션 생성. 예시:", rows[:3])

del blip
if device == "cuda": torch.cuda.empty_cache()

# %% [markdown]
# ### 3-1. 캡션 CSV 저장 → (선택) 사람이 수정 → metadata.jsonl 생성
# `captions.csv` 의 `text` 열을 Google Sheets 등에서 고친 뒤 다음 셀을 다시 실행하면 반영됩니다.
# 캡션을 몇 개 고쳤는지, 어떤 오류가 많았는지(예: 호랑이를 "고양이"로 인식)를 발표에 넣으면 좋습니다.

# %%
import pandas as pd
CAP_CSV = f"{BASE}/data/captions.csv"
cur_files = {(r["split"], r["file_name"], r["src"]) for r in rows}
if os.path.exists(CAP_CSV):
    prev = pd.read_csv(CAP_CSV)
    same_imgs = "src" in prev and set(zip(prev.split, prev.file_name, prev.src.fillna(""))) == cur_files
    same_trigger = prev["text"].astype(str).str.startswith(STYLE_TRIGGER).all()
    if not (same_imgs and same_trigger):
        print("이미지 구성이나 트리거가 바뀌어 captions.csv 를 새로 만듭니다 (이전 파일은 captions_old.csv 로 백업).")
        os.replace(CAP_CSV, CAP_CSV.replace(".csv", "_old.csv"))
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
if torch.cuda.is_available(): hed = hed.to("cuda")

for split in ["train", "test"]:
    for fn in tqdm(sorted(os.listdir(f"{PROC}/{split}")), desc=f"{split} 스케치"):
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
