# 문제 해결 기록 (발표 10점용)

| 날짜 | 노트북/셀 | 증상(에러 메시지) | 원인 | 해결 |
|---|---|---|---|---|
| 2026-12-07 | 01 / 수집·정제 | `cannot identify image file` 대량 발생 | Wikimedia 썸네일 요청이 요청 과다(429) 등으로 실패해 HTML 오류 페이지가 .jpg 로 저장됨 | 응답 상태·content-type·PIL verify 확인, 429 재시도, 원본 URL 대체, 깨진 파일 자동 정리 |
| 2026-12-07 | 01 / 정제 | 정제 셀이 28분 이상 끝나지 않음 | 일부 원본이 수천 px 고해상도라 전체 해상도로 디코딩·LANCZOS 리사이즈·phash 를 반복 | JPEG draft 로 디코딩 단계 축소, 1024px 로 먼저 줄인 뒤 처리, tqdm 진행률 표시 (대형 이미지 1장 0.4초) |
| 2026-12-07 | 01 / 수집 | 정제 후 train 29장 / test 3장으로 데이터 부족 | Wikimedia Commons 민화 카테고리의 사용 가능 이미지가 적음 (라이선스·형식 필터, 다운로드 실패) | 클리블랜드·메트 미술관 Open Access(CC0) 한국 회화 API 로 보강, 데이터 수에 따라 학습 step 자동 조정 |
| 2026-12-07 | 01 / 수집 | 수집 셀이 53분 넘게 끝나지 않음 | 실패한 다운로드마다 최대 4번 × 긴 대기(5~20초)로 재시도, 순차 처리. 메트 미술관 `/v1/search` 는 2026-10 폐기(410)되고 반복 요청 시 봇 차단 페이지 반환 | 병렬 다운로드(4~6개), 요청 시간 제한, 429 대기 최대 10초·1회, 연속 25회 실패 시 출처 중단 + 실패 원인 출력, 출처별 15분 제한. 메트 제외, Commons 한국 회화 카테고리 9개로 확대. 가짜 네트워크로 통합 테스트 (334 후보 → 34초) |
| 2026-12-07 | 01 / 정제 | 병풍·두루마리 같은 긴 그림은 가운데만 잘려 대부분 버려짐 | 정사각형 중앙 크롭 | 비율 1.5 이상이면 긴 방향으로 최대 4장 분할, train/test 는 원본 단위로 분할해 누수 방지 |
| 2026-12-08 | Kaggle / 02 학습 | `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` → 다음 셀에서 `no file named pytorch_lora_weights` | Kaggle 이미지에 기본 설치된 torchao 0.10 을 최신 peft 가 감지하고 LoRA 레이어 생성 단계에서 오류. 셸 명령(`!accelerate`)은 실패해도 노트북이 멈추지 않아 다음 셀에서 엉뚱한 오류로 보임 | torchao 제거(`pip uninstall -y torchao`), 학습 직후 가중치 파일 존재를 assert 로 확인, `huggingface_hub` 강제 업그레이드(-U) 제거 (datasets 4.8.5 가 hub<2.0 요구하는 충돌 경고) |
| 2026-12-08 | Kaggle / 02 학습 | 학습 첫 step 에서 `ValueError: Attempting to unscale FP16 gradients.` | `--mixed_precision fp16` 을 `accelerate launch` 에만 주고 학습 스크립트 인자에는 안 줌 → 스크립트가 `args.mixed_precision` 으로 LoRA 파라미터를 fp32 로 올리는 처리를 건너뛰어 fp16 그래디언트를 GradScaler 가 거부 | 스크립트 인자에도 `--mixed_precision="fp16"` 추가 |

## Kaggle 계정 정지 (NSFW 자동 탐지 오탐)
- 증상: 첫 실행 노트북이 Kaggle 자동 검토에서 "sexually suggestive (NSFW)"로 분류되어 계정 정지.
- 원인 추정: 수집 범주 중 `Category:Hyewon pungsokdo`(신윤복 풍속화)에 목욕·기방 장면 등 노출이 있는 고전 회화가 포함되고, 01 노트북이 샘플 이미지를 출력에 표시함.
- 해결: 해당 범주를 수집 목록에서 제외, Kaggle에 이의 신청. 교훈: 공개 플랫폼에서는 고전 미술이라도 자동 필터 기준으로 데이터를 선별해야 함.

## Colab Pro 단일 실행 대비 사전 점검 (GPU 없이 작은 모델로 전 과정 실행)
- 방법: SD1.5·ControlNet·CLIP 과 같은 구조의 아주 작은 모델을 로컬에서 만들고, Drive·HF 업로드를 가짜로 바꾼 뒤 02→04→05→03 노트북을 CPU 에서 처음부터 끝까지 실행.
- 발견 1: 학습 스크립트를 diffusers main 브랜치에서 받으면 매일 바뀌어 재현이 안 됨 → 릴리스 v0.43.0 (pip 패키지와 예제 스크립트 모두) 으로 고정.
- 발견 2: `gradio>=4.44,<6` 으로 고정하면 pip 가 huggingface_hub 를 1.x 로 내려 transformers import 가 깨짐 → gradio 버전 고정 제거.
- 발견 3: torchmetrics CLIPScore 는 허용된 모델 이름만 받고 77 토큰 넘는 캡션 처리가 버전마다 다름 → transformers CLIPModel 로 같은 정의(100·max(cos,0))를 직접 계산.
- 발견 4: 학습 중 검증 이미지 생성은 실패 지점만 늘리고 시간이 듦 → 끄고 학습 후 전/후 비교 셀에서 생성. 8-bit Adam 도 LoRA 에서는 이득이 거의 없어 제거.
- 개선: GPU 메모리 20GB 이상(L4/A100)이면 batch 4 + 체크포인팅 끔, T4 면 batch 1 × 누적 4 → 유효 배치 동일, 속도 2~4배. 학습 손실 그래프를 PNG 로 자동 저장.
- 확인: fp16 학습(GradScaler 경로), 중단 후 재실행 시 checkpoint 에서 이어 학습, 학습 중 끊긴 LoRA 폴더 건너뛰기, 05 의 업로드 파일 목록.

## 04 지표 계산 중 CUDA out of memory (Colab T4)
- 증상: Part C 에서 `fid.update(real_u8 ...)` 가 `CUDA out of memory. Tried to allocate 3.82 GiB`.
- 원인: 실제 그림 약 800장(299×299)을 Inception 에 한 번에 넣었고, 방법(5개)마다 실제 그림 특징을 KID·FID 각각 새로 계산함. 앞 단계 모델이 남긴 GPU 메모리도 겹침.
- 해결: 32장씩 나눠 넣기, 실제 그림 특징은 한 번만 계산하고 방법마다 생성 이미지 쪽만 초기화(`reset_real_features=False`), CLIP 점수도 16장씩 계산. 런타임이 재시작돼도 Part B 가 저장한 생성 이미지를 다시 읽어 Part C 부터 이어서 실행 가능.
- 배운 점: 작은 모델로 한 사전 점검은 메모리 문제를 잡지 못함 → 실제 데이터 크기에서 배치 처리가 필요한 곳을 따로 확인해야 함.

## 05 데이터셋 업로드 중 ImportError (get_parquet_column_options)
- 증상: `ds.push_to_hub(...)` 에서 `cannot import name 'get_parquet_column_options' from 'datasets.arrow_writer'`.
- 원인: 코랩에 미리 깔린 옛 datasets 가 이미 메모리에 올라온 상태에서 `pip install datasets==5.2.0` 으로 파일만 바뀜 → 메모리의 옛 모듈과 디스크의 새 모듈이 섞임 (5.2.0 자체에는 해당 함수가 있음을 확인).
- 해결: 세션 재시작 후 처음부터 다시 실행. 이후 05 첫 셀에 "설치된 버전과 메모리의 버전이 다르면 세션 자동 재시작" 검사를 추가.
- 배운 점: pip 로 이미 import 된 패키지 버전을 바꾸면 반드시 런타임을 재시작해야 함.
