# RTX 5080 사용자의 지옥 같은 디버깅 기록

Retrieval-based-Voice-Conversion-WebUI/infer/modules/vc/utils.py

위 경로에서 아래 추가

```
import torch
from fairseq.data.dictionary import Dictionary
from torch.serialization import add_safe_globals

# PyTorch 2.6+ 보안 허용 (HuBERT 체크포인트용)
add_safe_globals([Dictionary])
```


/home/ahnhs2k/pytorch-demo/Retrieval-based-Voice-Conversion-WebUI/infer/modules/train/extract_feature_print.py

위 경로에서 아래 추가

# PyTorch 2.6 대응: fairseq checkpoint pickle 허용 (trusted checkpoint 전제)
from fairseq.data.dictionary import Dictionary

torch.serialization.add_safe_globals([Dictionary])

with torch.serialization.safe_globals([Dictionary]):
    models, saved_cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task(
        [model_path],
        suffix="",
    )


# 사용 방법
CLI가 있긴 하나 WebUI 사용이 권장됩니다.

# 1-2. Feature + F0 추출 (CLI)
uv run infer/modules/train/extract_feature_print.py \
  --exp_dir logs/jpn-spk-saya \
  --sr 40k \
  --if_f0 1 \
  --f0method rmvpe_gpu \
  --device cuda:0 \
  --wav_dir /mnt/d/rvc/saya/wavs

# 1-3. Index 생성 (CLI)

(WebUI의 “Train feature index” 버튼)

python infer/modules/train/train_index.py \
  --exp_dir logs/jpn-spk-mai \
  --version v2

# 1-4. 모델 학습 (CLI)

(WebUI의 “Train model” 버튼)

python infer/modules/train/train.py \
  -e jpn-spk-mai \
  -sr 40k \
  -f0 1 \
  -bs 8 \
  -g 0 \
  -te 200 \
  -se 10 \
  -pg assets/pretrained_v2/f0G40k.pth \
  -pd assets/pretrained_v2/f0D40k.pth \
  -v v2

# 2-1. 단일 파일 추론

python infer/modules/vc/infer_cli.py \
  --model_path logs/jpn-spk-mai/G_200.pth \
  --index_path logs/jpn-spk-mai/added.index \
  --input_path /mnt/d/tts_data/ko_source/00001.wav \
  --output_path /mnt/d/tts_data/ko_rvc_out/00001.wav \
  --f0method rmvpe_gpu \
  --index_rate 0.7 \
  --protect 0.45 \
  --device cuda:0

# 2-2. 

for f in /mnt/d/tts_data/ko_source/*.wav; do
  name=$(basename "$f")
  python infer/modules/vc/infer_cli.py \
    --model_path logs/jpn-spk-mai/G_200.pth \
    --index_path logs/jpn-spk-mai/added.index \
    --input_path "$f" \
    --output_path "/mnt/d/tts_data/ko_rvc_out/$name" \
    --f0method rmvpe_gpu \
    --index_rate 0.7 \
    --protect 0.45 \
    --device cuda:0
done