# 제출 링크 (발표자료 "링크" 슬라이드에 그대로 사용)

> `<HF아이디>` 를 본인 것으로 바꾸세요. 05 노트북 마지막 셀이 실제 주소를 출력합니다.

## 소스코드
- GitHub: https://github.com/ljlj-111/sketch2style
- 압축파일: sketch2style.zip (e-class 제출)

## 데이터셋 (직접 구축)
- HuggingFace Dataset: https://huggingface.co/datasets/<HF아이디>/sketch2style-joseon
  - train / test split, 열: image, sketch, text
  - 원본 출처·라이선스: 같은 저장소의 `sources.csv`
- 원본 수집처 (퍼블릭 도메인 / CC 라이선스만 사용)
  - Wikimedia Commons 한국 회화 카테고리 (민화, 문자도, 책가도, 풍속화, 국립중앙박물관 소장 회화 등): https://commons.wikimedia.org/wiki/Category:Paintings_from_Korea
  - Cleveland Museum of Art Open Access (CC0): https://openaccess-api.clevelandart.org/

## 학습한 모델
- HuggingFace Model (LoRA + 모델 카드 + 평가표): https://huggingface.co/<HF아이디>/sd15-lora-r16-s2000-joseon

## 사용한 Foundation 모델 / 오픈소스
- Stable Diffusion 1.5: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- ControlNet scribble: https://huggingface.co/lllyasviel/control_v11p_sd15_scribble
- BLIP-large (캡션): https://huggingface.co/Salesforce/blip-image-captioning-large
- diffusers LoRA 학습 스크립트: https://github.com/huggingface/diffusers/tree/main/examples/text_to_image
- controlnet_aux (HED): https://github.com/huggingface/controlnet_aux
- pix2pix 참고 구현: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
