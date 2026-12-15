"""Write the token ids the original tokenizer gives, for test-tokenizer-qwen38.

  python make_tokenizer_cases.py <ckpt dir with tokenizer.json> <reference dumps dir> <out.txt>

Two kinds of case, one block each, every string hex-encoded UTF-8 so the file needs no escaping:

  prompt <name>          a reference case (dump_reference.py): the chat text it ran, and its token ids
  user <hex>             the user text
  images <n> <tokens>    images in the turn, image tokens each (<|image_pad|> repeats)
  chat <hex>             the chat template's output, as transformers rendered it
  ids <n> <id> ...       the prompt's token ids, as the model ran them
  gen <n> <id> ...       the generated ids
  gentext <hex>          their decode, skip_special_tokens=True

  text <name>            a stress string, no chat template
  raw <hex>              the string
  ids <n> <id> ...       tokenizer(string, add_special_tokens=False)
  dec <hex>              decode(ids, skip_special_tokens=False)
"""

import glob
import json
import os
import sys

from safetensors.torch import load_file
from transformers import AutoTokenizer

STRESS = [
    ("ascii", "Hello, world! The quick brown fox jumps over the lazy dog."),
    ("korean", "안녕하세요. Vulkan은 크로스 플랫폼 그래픽스 API입니다. 한국어 띄어쓰기와   공백도 확인합니다."),
    ("mixed_cjk", "日本語の文章と中文句子，还有 English words 섞인 문장。"),
    ("numbers", "3.14159 1234567890 2026-12-15 0x1F 1e-6 -42 100,000"),
    ("code", 'def is_prime(n: int) -> bool:\n    """Check."""\n\tif n < 2:\n        return False  # tab & spaces\n'),
    ("whitespace", "  leading\n\n\ntrailing  \r\n\tmixed  nbsp　ideographic "),
    ("emoji", "emoji 🙂👍🏽 family 👨‍👩‍👧 flags 🇰🇷 zwj"),
    ("accents", "café naïve Ångström ñandú résumé (NFC é) vs (NFD é)"),
    ("specials", "<|im_start|>user\nhi<|im_end|>\n<|vision_start|><|image_pad|><|vision_end|><think>\n\n</think>\n\n"),
    ("contractions", "I'm sure you'll see they've won't-can't it's OK, isn'T it? WE'LL"),
    ("symbols", "∑∫√∞ ≠ ≤ ≥ → ← ※ © ® ™ € £ ¥ ₩ ° µ"),
    ("long_word", "pneumonoultramicroscopicsilicovolcanoconiosis supercalifragilisticexpialidocious"),
    ("urls", "https://huggingface.co/Qwen/Qwen3.8-27B?tab=files#readme user@example.com"),
    ("bytes", "control\x01\x02 chars and a replacement � mark"),
]


def hx(s):
    return s.encode("utf-8").hex()


def main():
    ckpt, dumps, out = sys.argv[1:4]
    tok = AutoTokenizer.from_pretrained(ckpt)
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    lines = []

    for case_dir in sorted(glob.glob(os.path.join(dumps, "*"))):
        meta = json.load(open(os.path.join(case_dir, "meta.json")))
        ref = load_file(os.path.join(case_dir, "ref.safetensors"))
        ids = ref["input_ids"].tolist()
        gen = ref["generated_ids"].tolist()
        n_images = 1 if meta["case"].get("image") else 0
        per_image = ids.count(pad) // n_images if n_images else 0
        lines += [
            f"prompt {meta['case']['name']}",
            f"user {hx(meta['case']['prompt'])}",
            f"images {n_images} {per_image}",
            f"chat {hx(meta['chat_text'])}",
            f"ids {len(ids)} " + " ".join(map(str, ids)),
            f"gen {len(gen)} " + " ".join(map(str, gen)),
            f"gentext {hx(tok.decode(gen, skip_special_tokens=True))}",
        ]

    for name, s in STRESS:
        ids = tok(s, add_special_tokens=False)["input_ids"]
        lines += [
            f"text {name}",
            f"raw {hx(s)}",
            f"ids {len(ids)} " + " ".join(map(str, ids)),
            f"dec {hx(tok.decode(ids, skip_special_tokens=False))}",
        ]

    open(out, "w").write("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {out}")


if __name__ == "__main__":
    main()
