# %% [markdown]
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
# ---
# # ▶ 01. 데이터셋 구축
# %% [markdown]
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
# /kaggle/working/sketch2style/data/
#   raw/                 ← 수집한 원본 (직접 모은 그림도 넣을 수 있음)
#   sources.csv          ← 출처·라이선스 기록
#   processed/train/     ← 512px 이미지 + metadata.jsonl
#   processed/test/
#   sketch/train/, sketch/test/   ← 같은 파일명의 스케치 (흰 선, 검은 배경)
# ```

# %% [markdown]
# ## 0. 설정

# %%

import os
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
print("직접 모은 그림이 있다면 지금 /kaggle/working/sketch2style/data/raw/ 에 넣고 sources.csv 에 한 줄 추가한 뒤 다음 셀로 가세요.")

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
# ⏱ 수백 장 기준 GPU 2~3분, CPU 10~20분. 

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
# %% [markdown]
# ---
# # ▶ 02. 화풍 LoRA 학습
# %% [markdown]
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
import torch
assert torch.cuda.is_available(), "GPU 가 없습니다. Session options 에서 GPU 를 선택한 뒤 다시 실행하세요."
!nvidia-smi --query-gpu=name,memory.total --format=csv

# %% [markdown]
# ## 1. 설치
# 학습 스크립트와 라이브러리 버전이 어긋나지 않도록 **릴리스 v0.43.0 으로 고정**합니다.
# (처음에는 main 브랜치를 받았는데, main 은 매일 바뀌어서 개발 버전을 요구하는 등 재현이 안 되는 문제가 있었음)

# %%
%cd /tmp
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
TRAIN_DIR = "/tmp/train_local"          # 학습용 로컬 복사본
OUTPUT_DIR = f"{BASE}/outputs/lora_r{RANK}_s{STEPS}"
print(OUTPUT_DIR)
!rm -rf "{TRAIN_DIR}" && cp -r "{TRAIN_DIR_DRIVE}" "{TRAIN_DIR}" && ls "{TRAIN_DIR}" | wc -l

# %% [markdown]
# ## 3. 학습
# - `--checkpointing_steps` 로 500 step 마다 체크포인트를 저장합니다 (같은 세션에서 셀을 다시 실행하면 이어서 학습).
# - T4 는 bf16 미지원 → fp16 사용. `--mixed_precision` 은 accelerate 와 **스크립트 인자 양쪽에** 줘야 함 (스크립트 쪽이 빠지면 LoRA 가중치가 fp32 로 변환되지 않아 `Attempting to unscale FP16 gradients` 오류).
# - 검증 이미지 생성(`--validation_prompt`)은 끄고, 학습 후 아래 5번 셀에서 직접 전/후 비교를 만듭니다 (학습 시간 절약 + 학습 도중 실패 지점 줄이기).
# - 8-bit Adam(bitsandbytes)은 쓰지 않습니다. LoRA 파라미터는 수 MB 라서 메모리 이득이 거의 없고, bitsandbytes 버전 문제로 실패할 위험만 있음.

# %%
!accelerate launch --mixed_precision="fp16" /tmp/diffusers/examples/text_to_image/train_text_to_image_lora.py \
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
# %% [markdown]
# ---
# # ▶ 04. pix2pix 베이스라인 + 평가
# %% [markdown]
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
assert torch.cuda.is_available(), "GPU 가 없습니다. Session options 에서 GPU 를 선택하세요."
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
        # 처음에 한 번만 읽어 메모리에 보관 (256px 수백 장 = 수십 MB)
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
if os.path.exists(CKPT):                                    # 중단 시 이어 학습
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
# %% [markdown]
# ---
# # ▶ 05. HuggingFace 업로드
# %% [markdown]
#
# 과제 규칙의 "HuggingFace card / GitHub repo 링크"와 "데이터셋 경로(발표자료에 포함)"를 만족시키기 위해,
# 직접 만든 데이터셋과 학습한 LoRA 를 HuggingFace Hub 에 올리고 카드(README)를 자동으로 작성합니다.
#
# 준비: https://huggingface.co/settings/tokens 에서 **Write** 권한 토큰 생성 →
# Kaggle Add-ons → Secrets 에 `HF_TOKEN` 으로 저장하고 이 노트북에 연결하세요 (맨 위 설정 셀에서 이미 로그인됨).

# %%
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
