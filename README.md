![magi-logo](https://raw.githubusercontent.com/SandAI-org/MAGI-1/main/figures/logo_black.png)

---

# MAGI-2

MAGI-2 is an audio-video generation model: from a text prompt, optionally with a first-frame image or reference
images / videos / audio, it generates a 540p or 720p video at 25 or 12.5 fps together with its sound.
Higgsfield AI’s fork of [SandAI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2) adds MXFP8 attention
and fused kernels for mixture-of-experts layers.

## Requirements

- 8 GPUs with about 240 GB of memory each: every GPU holds about 146 GB of weights in bf16, and the peak is about
  233 GB for a 30 s clip.
- The [Dockerfile](Dockerfile)'s environment: PyTorch 2.16 (CUDA 13.2) and the exact versions of
  [`requirements.lock`](requirements.lock), on the `nvcr.io/nvidia/pytorch:25.10-py3` image, which provides Python 3.12
  and the CUDA 13.0 toolkit. The container does not run as root; `--user` makes the files it writes yours:

```bash
docker build -t magi-2:local .
docker run --gpus all --ipc host --user "$(id -u):$(id -g)" -it -v $PWD:/workspace -v /path/to/ckpt:/workspace/ckpt magi-2:local
```

## Checkpoints

The MAGI-2 weights are at [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on Hugging Face; the text encoder
and the VAEs come from their authors. Download them into `ckpt/` in the repository root (or into the directory set by
`MAGI2_CKPT_ROOT`):

```bash
hf download sand-ai/MAGI-2 --local-dir ckpt/base
hf download Qwen/Qwen3.5-27B --local-dir ckpt/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ckpt/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ckpt/ear_vae
# Optional, only for --video-decoder turbo
hf download sand-ai/MAGI-2-TurboVAED --local-dir ckpt/turbo_vae
```

```
ckpt/
├── base/            # MAGI-2
├── turbo_vae/       # Turbo-VAED video decoder (optional)
├── text_encoder/    # Qwen3.5-27B
├── vae/Wan2.2_VAE.pth   # Wan2.2 VAE
└── ear_vae/         # εar-VAE audio VAE
```

## Inference

```bash
# Image-to-video
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/

# Text-to-video with references, called ref_1, ref_2, ... in the prompt
torchrun --nproc_per_node=8 inference/pipeline/entry.py --prompt "ref_1 walks into the room of ref_2 ..." \
    --reference-groups '[{"image_path": "person.png"}, {"video_path": "room.mp4", "audio_path": "room.mp4"}]'

# The demo prompts in assets/
bash scripts/run_demo.sh
```

Common options: `--resolution 720p|540p` (default 720p), `--fps 25|12.5` (default 25), `--seconds` (clip length), `--aspect-ratio 16:9|9:16|4:3|3:4|1:1|21:9`, `--seed`, `--samples` (a
JSON list of requests, run with one model load) and `--video-decoder wan|turbo` (default `wan`, the Wan2.2
VAE's decoder; `turbo` decodes with Turbo-VAED instead).

Prompts are used exactly as given, and inference sends nothing to an outside service. The model works best with long,
detailed captions, like the prompts in [`assets/`](assets). To rewrite a short prompt into one with an LLM of your choice
(any OpenAI-compatible endpoint, which then receives the prompt and the image), run the enhancer yourself and pass its
result as the prompt:

```python
from inference.prompt_enhancement import OpenAICompatibleClient, PromptEnhancer

client = OpenAICompatibleClient(api_key="...", base_url="https://...")
print(PromptEnhancer(client, model="...").enhance("a cat on a beach"))  # image="first_frame.png" for image-to-video
```

## License

The MAGI-2 weights, this inference code and its documentation are released under the
[MAGI Model Community License Agreement v1.0](LICENSE). Read it in full before you use them; in short:

- **Non-commercial use is free:** personal learning and creative work, non-profit teaching, academic research and
  non-profit open-source projects may download, run, modify and share MAGI-2 and what it generates.
- **Commercial use needs a separate written license,** whatever the scale. That includes any use by a for-profit
  organization, internal evaluation included, and offering MAGI-2 to others as a hosted service. Write to
  [opensource@sand.ai](mailto:opensource@sand.ai).
- **No training of other models:** MAGI-2 and its outputs may not be used to train, fine-tune or distill other models
  without our written permission. Fine-tunes, LoRAs, quantizations and other derivatives of MAGI-2 itself are allowed
  for non-commercial purposes.
- **Redistribution** must keep [LICENSE](LICENSE) and [NOTICE](NOTICE), mark modified files, and name a derivative
  model as based on MAGI. Recipients must be bound by the same restrictions.
- **Acceptable use:** every use is subject to the Acceptable Use Policy in Annex 1 of the license.

Files adapted from other open-source projects keep their original licenses, listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md); [NOTICE](NOTICE) carries the attribution notices. The text
encoder, Wan2.2 VAE and εar-VAE weights are under their authors' licenses.

## Acknowledgements

MAGI-2 builds on [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Qwen3.5](https://github.com/QwenLM),
[Turbo-VAED](https://github.com/hustvl/Turbo-VAED), [εar-VAE](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE),
[stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools),
[diffusers](https://github.com/huggingface/diffusers) and [FlashAttention](https://github.com/Dao-AILab/flash-attention).
