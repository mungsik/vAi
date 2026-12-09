"""Run the original Qwen3.8 (transformers Qwen3_5ForConditionalGeneration) and save reference outputs.

For each case the script
  1. builds the inputs with the original processor and chat template,
  2. generates greedily (no sampling, no repetition penalty),
  3. runs one teacher-forced forward over prompt + generated tokens,
and writes <out>/<case>/ref.safetensors and <out>/<case>/meta.json.

Tensors in ref.safetensors:
  input_ids        [T_prompt]            int64   prompt token ids
  full_ids         [T_full]              int64   prompt + generated ids
  generated_ids    [N]                   int64
  position_ids     [3, T_full]           int64   MRoPE positions (t, h, w)
  hidden_states    [L + 1, T_full, H]    fp32    embeddings, then the output of every decoder layer
  logits           [T_full, V]           fp32    teacher-forced logits
  pixel_values     [P, C]                fp32    image cases only
  image_grid_thw   [1, 3]                int64   image cases only
  image_embeds     [T_img, H]            fp32    vision tower + merger output, image cases only

Run with the venv that has transformers==5.26.0 and neither fla nor causal_conv1d installed, so the
gated delta rule and the causal conv run their torch implementations.

Hub kernels are switched off (USE_HUB_KERNELS=NO) before transformers is imported. Without this, on a
GPU transformers downloads third-party kernels from the Hub (for example Atlas-Inference/gdn for the
whole GatedDeltaNet layer) and the reference would no longer be the torch implementation.
"""

import os

os.environ["USE_HUB_KERNELS"] = "NO"

import argparse
import hashlib
import importlib.util
import json
import time

import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor

IMAGE_PIXELS = 448 * 448  # smart resize min_pixels = max_pixels

CASES = [
    {"name": "text_ko", "prompt": "Vulkan이 무엇인지 세 문장으로 설명해 줘."},
    {"name": "text_en", "prompt": "Write a short Python function that checks whether a number is prime."},
    {"name": "image_dog", "prompt": "Describe this image in two sentences.", "image": "data/images/dog.jpg"},
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_inputs(processor, case, vai_root):
    content = []
    image = None
    if "image" in case:
        image = Image.open(os.path.join(vai_root, case["image"])).convert("RGB")
        content.append({"type": "image"})
    content.append({"type": "text", "text": case["prompt"]})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    kwargs = {}
    if image is not None:
        kwargs["images"] = [image]
        kwargs["images_kwargs"] = {"size": {"shortest_edge": IMAGE_PIXELS, "longest_edge": IMAGE_PIXELS}}
    inputs = processor(text=[text], return_tensors="pt", **kwargs)
    return text, inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local checkpoint dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vai-root", required=True, help="vAi checkout, for data/images")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--cases", nargs="*", help="subset of case names")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu, or cuda for a ROCm/CUDA build of torch")
    args = ap.parse_args()

    for pkg in ("fla", "causal_conv1d"):
        if importlib.util.find_spec(pkg) is not None:
            raise SystemExit(f"{pkg} is installed: uninstall it so the torch reference path runs")
    if args.threads:
        torch.set_num_threads(args.threads)

    dtype = getattr(torch, args.dtype)
    processor = AutoProcessor.from_pretrained(args.model)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype, device_map=args.device)
    model.eval()
    print(f"loaded {args.model} as {args.dtype} in {time.time() - t0:.0f}s", flush=True)

    tok = processor.tokenizer
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]

    # Capture the MRoPE positions and the vision output the model actually used.
    captured = {}

    def lm_pre_hook(_module, _args, kwargs):
        if "position_ids" not in captured and kwargs.get("position_ids") is not None:
            captured["position_ids"] = kwargs["position_ids"].detach().clone()

    model.model.language_model.register_forward_pre_hook(lm_pre_hook, with_kwargs=True)

    cases = [c for c in CASES if not args.cases or c["name"] in args.cases]
    for case in cases:
        case_dir = os.path.join(args.out, case["name"])
        os.makedirs(case_dir, exist_ok=True)
        text, inputs = build_inputs(processor, case, args.vai_root)
        inputs = inputs.to(args.device)
        prompt_len = inputs["input_ids"].shape[1]
        print(f"[{case['name']}] prompt tokens: {prompt_len}", flush=True)

        with torch.inference_mode():
            t0 = time.time()
            gen = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                eos_token_id=eos_ids,
            )
            gen_time = time.time() - t0
            full_ids = gen[0]
            generated = full_ids[prompt_len:]
            print(f"[{case['name']}] generated {len(generated)} tokens in {gen_time:.0f}s", flush=True)

            # Teacher-forced forward over prompt + generated tokens.
            tf_inputs = dict(inputs)
            tf_inputs["input_ids"] = full_ids.unsqueeze(0)
            tf_inputs["attention_mask"] = torch.ones_like(tf_inputs["input_ids"])
            if "mm_token_type_ids" in tf_inputs:
                pad = torch.zeros(1, len(generated), dtype=tf_inputs["mm_token_type_ids"].dtype, device=args.device)
                tf_inputs["mm_token_type_ids"] = torch.cat([tf_inputs["mm_token_type_ids"], pad], dim=1)
            captured.clear()
            t0 = time.time()
            out = model(**tf_inputs, output_hidden_states=True, use_cache=False)
            print(f"[{case['name']}] teacher-forced forward in {time.time() - t0:.0f}s", flush=True)

            tensors = {
                "input_ids": inputs["input_ids"][0].clone(),
                "full_ids": full_ids.clone(),
                "generated_ids": generated.clone(),
                "hidden_states": torch.stack([h[0] for h in out.hidden_states]).float().contiguous(),
                "logits": out.logits[0].float().contiguous(),
            }
            pos = captured.get("position_ids")
            if pos is not None:
                pos_source = "model"
                tensors["position_ids"] = pos[:, 0].long().contiguous() if pos.dim() == 3 else pos.long().contiguous()
            else:
                # Text only: the model leaves position_ids to the text model, which uses 0..T-1 on all three axes.
                pos_source = "arange"
                tensors["position_ids"] = torch.arange(len(full_ids), device=full_ids.device).expand(3, -1).contiguous()
            if "pixel_values" in inputs:
                tensors["pixel_values"] = inputs["pixel_values"].float().contiguous()
                tensors["image_grid_thw"] = inputs["image_grid_thw"].long().contiguous()
                img = model.model.get_image_features(
                    inputs["pixel_values"].to(dtype), inputs["image_grid_thw"], return_dict=True
                )
                tensors["image_embeds"] = torch.cat(img.pooler_output, dim=0).float().contiguous()

        tensors = {k: v.cpu().contiguous() for k, v in tensors.items()}
        save_file(tensors, os.path.join(case_dir, "ref.safetensors"))

        meta = {
            "case": case,
            "chat_text": text,
            "generated_text": tok.decode(generated, skip_special_tokens=True),
            "prompt_tokens": prompt_len,
            "generated_tokens": len(generated),
            "eos_token_ids": eos_ids,
            "position_ids_source": pos_source,
            "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "repetition_penalty": 1.0},
            "enable_thinking": False,
            "image_pixels": IMAGE_PIXELS if "image" in case else None,
            "image_sha256": sha256(os.path.join(args.vai_root, case["image"])) if "image" in case else None,
            "model": args.model,
            "dtype": args.dtype,
            "device": torch.cuda.get_device_name(0) if args.device != "cpu" else "cpu",
            "torch": torch.__version__,
            "use_hub_kernels": os.environ["USE_HUB_KERNELS"],
            "transformers": transformers.__version__,
            "generate_seconds": round(gen_time, 1),
            "shapes": {k: list(v.shape) for k, v in tensors.items()},
        }
        with open(os.path.join(case_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[{case['name']}] -> {meta['generated_text']!r}", flush=True)


if __name__ == "__main__":
    main()
