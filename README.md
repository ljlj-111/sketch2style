# Sketch2Style: 손 스케치 → 조선 회화풍 이미지 생성 (SD1.5 + ControlNet + LoRA)

코랩에서 열기: [01_build_dataset](https://colab.research.google.com/github/ljlj-111/sketch2style/blob/main/01_build_dataset.ipynb) · [02_train_lora](https://colab.research.google.com/github/ljlj-111/sketch2style/blob/main/02_train_lora.ipynb) · [03_demo_controlnet](https://colab.research.google.com/github/ljlj-111/sketch2style/blob/main/03_demo_controlnet.ipynb) · [04_pix2pix_baseline_and_eval](https://colab.research.google.com/github/ljlj-111/sketch2style/blob/main/04_pix2pix_baseline_and_eval.ipynb) · [05_publish_to_hub](https://colab.research.google.com/github/ljlj-111/sketch2style/blob/main/05_publish_to_hub.ipynb)

`src/` 에는 노트북과 같은 내용의 파이썬 소스(`# %%` 셀 형식)가 있고, `python3 tools/py2nb.py . src/*.py` 로 노트북을 다시 만듭니다.

시각지능학습 기말 프로젝트 코드. Google Colab GPU(T4 / L4 / A100) 기준이며, GPU 메모리에 맞춰 배치 설정이 자동으로 바뀝니다.

## 사용한 Foundation 모델 / 코드 (발표자료에 링크 첨부)
| 역할 | 링크 |
|---|---|
| 베이스 생성 모델 | https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5 |
| 구도 제어 (ControlNet scribble) | https://huggingface.co/lllyasviel/control_v11p_sd15_scribble |
| LoRA 학습 스크립트 | https://github.com/huggingface/diffusers/tree/v0.43.0/examples/text_to_image |
| 자동 캡션 | https://huggingface.co/Salesforce/blip-image-captioning-large |
| 스케치 추출 (HED) | https://github.com/huggingface/controlnet_aux |
| 베이스라인 (pix2pix) | https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix |

## 실행 순서
| 노트북 | 하는 일 | 소요 (T4 / A100) |
|---|---|---|
| `01_build_dataset.ipynb` | Commons·클리블랜드 미술관에서 공개 라이선스 한국 회화 수집(병렬, 시간 제한), 정제·중복제거·512 크롭(긴 그림은 분할), train/test 분할, BLIP 캡션(+수정), HED 스케치 쌍 생성. **GPU 없이도 실행 가능** | CPU 30~40분 / GPU 15분 |
| `02_train_lora.ipynb` | SD1.5 화풍 LoRA 학습 (rank 16, 최대 2000 step, 유효 배치 4), 손실 그래프·전/후 비교 그림 저장 | 2~2.5시간 / 30~40분 |
| `03_demo_controlnet.ipynb` | ControlNet+LoRA 추론, Gradio 데모 (손그림/업로드) → 녹화용 | 5분 |
| `04_pix2pix_baseline_and_eval.ipynb` | pix2pix 학습(100 epoch), 모든 방법 테스트셋 생성, KID/FID/CLIP/Edge-IoU, 비교 그림 | 50~60분 / 20분 |
| `05_publish_to_hub.ipynb` | 데이터셋·LoRA 를 HuggingFace 에 올리고 데이터셋/모델 카드 자동 작성, 제출 링크 출력 | 5분 |

### Kaggle 에서 실행하기 (Colab 무료 GPU 가 안 잡힐 때)
| 노트북 | 하는 일 |
|---|---|
| `kaggle_train_all.ipynb` | 01 → 02 → 04 → 05 를 한 세션에서 실행 (데이터 수집부터 HF 업로드까지, 약 3~3.5시간). **Save & Run All (Commit)** 으로 돌리면 브라우저를 닫아도 끝까지 실행 |
| `kaggle_demo.ipynb` | HF 에 올라간 LoRA·테스트 스케치를 받아 Gradio 데모 실행 (녹화용) |

준비: Kaggle 전화번호 인증 → New Notebook → File → Import Notebook → Link 에 `https://raw.githubusercontent.com/ljlj-111/sketch2style/main/kaggle_train_all.ipynb` → Session options 에서 GPU T4 x2·Internet On → Add-ons → Secrets 에 `HF_TOKEN`. 자세한 순서는 노트북 맨 위에 있습니다.
Kaggle 노트북은 `python3 tools/make_kaggle.py && python3 tools/py2nb.py . src/kaggle_*.py` 로 Colab 소스에서 자동 생성됩니다.

모든 데이터와 결과는 Google Drive의 `MyDrive/sketch2style/` 에 저장되어 런타임이 끊겨도 남습니다.

```
MyDrive/sketch2style/
  data/raw/            ← 01 노트북이 Wikimedia Commons + 클리블랜드 미술관(CC0)에서 자동 수집 (직접 모은 그림 추가 가능)
  data/sources.csv     ← 출처·라이선스
  data/captions.csv    ← 자동 캡션 (수정 가능)
  data/processed/{train,test}/   이미지 + metadata.jsonl
  data/sketch/{train,test}/      스케치
  outputs/lora_r16_s1600/        LoRA 가중치 (pytorch_lora_weights.safetensors)
  outputs/pix2pix/  outputs/eval/metrics.csv  outputs/figures/*.png
```

### 시작하기
1. 이 폴더(노트북 4개)를 Google Drive 에 올리고, 각 `.ipynb` 를 더블클릭 → **Google Colaboratory 로 열기**.
2. 01 은 CPU 런타임으로 실행 (GPU 사용량 절약). 02~04 는 런타임 > 런타임 유형 변경 > GPU (Colab Pro 면 A100 또는 L4 가 빠름).
3. 01 → 02 → 04 → 05 → 03 순서로 실행. 각 노트북은 **런타임 > 모두 실행** 한 번이면 끝까지 돌아갑니다. 끝나면 런타임 > 연결 해제 및 런타임 삭제 (Pro 컴퓨팅 단위 절약).
4. 05 전에 코랩 왼쪽 🔑(보안 비밀)에 `HF_TOKEN`(write 권한)을 저장하고 노트북 액세스를 켜세요.
5. 다른 화풍을 쓰려면 01 의 `CATEGORIES` 와 각 노트북의 `STYLE_TRIGGER`(04 는 `STYLE_TEXT` 도)를 바꾸세요.

### Ablation (기술 설명·결과 분석 점수용)
- 02 노트북에서 `RANK`(4/16/64) 또는 `STEPS`(1000/2000)를 바꿔 여러 번 실행 → 04가 `outputs/lora_*` 를 모두 자동 비교합니다.
- 04는 LoRA 강도 0 / 0.4 / 0.7 / 1.0 도 비교해 "화풍 vs 구도 보존" trade-off 그래프를 그립니다.

## 제출 규칙 대응 (HF card / GitHub repo / 데이터셋 경로)
| 규칙 | 이 프로젝트에서 |
|---|---|
| HuggingFace card 또는 GitHub repo 이용 + 링크 | 사용 모델 카드(SD1.5, ControlNet, BLIP) + diffusers GitHub 예제 스크립트 사용, 위 표에 링크 |
| 소스코드 압축파일 | 이 폴더 전체 (`sketch2style.zip`), 같은 내용을 GitHub 저장소에도 올림 |
| 데이터셋 경로 (발표자료에 포함) | 05 노트북이 만드는 `https://huggingface.co/datasets/leeju122/sketch2style-joseon` |
| 학습 결과물 | 05 노트북이 만드는 `https://huggingface.co/leeju122/sd15-lora-r16-s1600-joseon` (모델 카드에 평가표 포함) |

`SUBMISSION.md` 에 발표자료 "링크" 슬라이드용 문구가 있으니 아이디만 바꿔서 쓰세요.

### GitHub 저장소
코드 저장소: https://github.com/ljlj-111/sketch2style

## Claude Code 와 Colab 같이 쓰기
코랩 셀을 Claude 가 직접 실행할 수는 없으므로, 아래 둘 중 편한 방법을 쓰세요.

**A. (가장 간단) Drive 공유 폴더 방식** — 노트북은 Drive에 두고 코랩에서 실행, 에러가 나면 셀 출력(에러 메시지 전체)을 이 프로젝트 스레드에 붙여 넣으면 수정본을 드립니다. 에러와 해결 과정을 `troubleshooting_log.md` 에 쌓아 두면 발표의 "문제 해결(10점)" 슬라이드가 됩니다.

**B. 코랩 런타임 안에서 Claude Code 실행** — 코랩 왼쪽 아래 **터미널**을 열고:
```bash
curl -fsSL https://claude.ai/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"
cd /content/drive/MyDrive/sketch2style && claude
```
표시되는 로그인 URL을 브라우저에서 열어 인증하면, Claude Code 가 GPU 런타임에서 직접 파일을 읽고 고치고 학습 명령을 실행할 수 있습니다. (런타임이 재시작되면 설치를 다시 해야 합니다.)

## 자주 나는 문제와 해결
| 증상 | 원인 / 해결 |
|---|---|
| `CUDA out of memory` | T4 에서는 batch 1 × 누적 4 + `--gradient_checkpointing` 이 자동 적용. 그래도 나면 RES 448, RANK 8 |
| 학습 도중 코랩 연결 끊김 | 500 step 마다 Drive 체크포인트, 같은 셀 재실행 시 `latest` 에서 재개 |
| `bf16 is not supported` | T4 는 fp16 만 지원 → `--mixed_precision fp16` |
| 생성 이미지가 새까맣게 나옴 | safety checker 오탐 → `safety_checker=None` |
| 손그림 입력 결과가 엉망 | scribble ControlNet 은 검은 배경/흰 선 → 캔버스 이미지 반전 (03에 구현) |
| 학습 데이터 그림만 똑같이 나옴 (과적합) | STEPS 감소, rank 감소, LoRA 강도 0.6~0.8 |
| 스크립트 인자 오류 / `check_min_version` 오류 | diffusers 버전과 예제 스크립트 버전 불일치 → 둘 다 릴리스 v0.43.0 으로 고정 |
| `ImportError: ... torchao` | 구버전 torchao 와 peft 충돌 → `pip uninstall torchao` |
| `Attempting to unscale FP16 gradients` | `--mixed_precision fp16` 을 accelerate 와 학습 스크립트 양쪽에 지정해야 LoRA 가중치가 fp32 로 유지됨 |
| gradio 설치 후 transformers import 오류 | gradio 를 낮은 버전으로 고정하면 huggingface_hub 가 같이 내려감 → 버전 고정 없이 설치 |
| Kaggle 계정 정지 (NSFW 자동 탐지) | 수집한 고전 풍속화 중 노출 장면이 샘플 출력에 표시됨 → 해당 그림 자동 제외 (`EXCLUDE`) |
| FID 값이 이상하게 큼 | 테스트 표본이 적어 FID 편향 → KID 를 주 지표로 |
| 수집 셀이 끝나지 않음 | 실패한 요청을 오래 재시도했음 → 병렬 다운로드 + 요청 시간 제한 + 연속 실패 시 출처 중단 + 출처별 15분 제한 |
| `cannot identify image file` | 서버가 이미지 대신 오류 페이지를 줌 → 응답 형식 검사 후 저장, 깨진 파일 자동 정리 |
| 메트 미술관 API 410 오류 | `/v1/search` 가 2026-10 폐기되고 봇 차단이 강해짐 → 출처에서 제외 |
