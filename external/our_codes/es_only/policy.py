"""Hugging Face policy: generation has no access to the fitness oracle."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from .core import parse_sequence


def prompt(key):
    return "<inc> " + json.dumps(list(key)) + "\n"


def load_policy(checkpoint, device, *, local_only=True):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=local_only)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer requires EOS or PAD")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=local_only, torch_dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


class ParameterSpace:
    """Output-head task token rows + final LayerNorm; optional final NeoX blocks.

    Selected parameters stay in float32 so small perturbations survive rounding.
    Tied input/output embeddings are rejected rather than silently perturbed.
    """

    def __init__(self, model, tokenizer, states, last_blocks=0):
        head = model.get_output_embeddings().weight
        if head.data_ptr() == model.get_input_embeddings().weight.data_ptr():
            raise ValueError("This pilot requires an untied output head (e.g. Pythia)")
        texts = [str(i) for i in range(states)] + [" " + str(i) for i in range(states)]
        texts += ["[", "]", ",", " ", "\n", "<inc>"]
        tokens = {i for text in texts for i in tokenizer.encode(text, add_special_tokens=False)}
        if tokenizer.eos_token_id is not None:
            tokens.add(tokenizer.eos_token_id)
        rows = torch.tensor(sorted(tokens), device=head.device)
        names = {id(p): name for name, p in model.named_parameters()}
        self.entries = [(names[id(head)], head, rows)]
        if hasattr(model, "gpt_neox"):
            norm = model.gpt_neox.final_layer_norm
            blocks = model.gpt_neox.layers
        else:
            raise ValueError("Initial implementation supports GPTNeoX/Pythia models")
        self.entries.extend((names[id(p)], p, None) for p in norm.parameters())
        if not 0 <= last_blocks <= len(blocks):
            raise ValueError("Invalid number of final transformer blocks")
        if last_blocks:
            for block in blocks[-last_blocks:]:
                self.entries.extend((names[id(p)], p, None) for p in block.parameters())
        if any(p.dtype != torch.float32 for _, p, _ in self.entries):
            raise ValueError("ES parameters must be float32")
        self.sizes = [p.numel() if r is None else p[r].numel() for _, p, r in self.entries]

    def description(self):
        return [{"name": n, "shape": list(p.shape), "rows": None if r is None else r.tolist(), "numel": s}
                for (n, p, r), s in zip(self.entries, self.sizes)]

    def read(self):
        return torch.cat([(p if r is None else p[r]).detach().flatten() for _, p, r in self.entries]).clone()

    @torch.no_grad()
    def write(self, vector):
        if vector.numel() != sum(self.sizes):
            raise ValueError("Parameter vector size mismatch")
        for (_, param, rows), value in zip(self.entries, vector.split(self.sizes)):
            if rows is None:
                param.copy_(value.reshape_as(param))
            else:
                param.index_copy_(0, rows, value.reshape(len(rows), *param.shape[1:]))


class EndOfList(StoppingCriteria):
    def __init__(self, tokenizer, start):
        self.tokenizer, self.start = tokenizer, start

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.start:], skip_special_tokens=True)
        return torch.tensor(["]" in text for text in texts], device=input_ids.device)


class Generator:
    def __init__(self, model, tokenizer, dim, states, max_new_tokens=128):
        self.model, self.tokenizer = model, tokenizer
        self.dim, self.states, self.max_new_tokens = dim, states, max_new_tokens
        self.generated = 0

    @torch.inference_mode()
    def __call__(self, sequences):
        self.model.eval()
        batch = self.tokenizer([prompt(k) for k in sequences], padding=True,
                               return_token_type_ids=False, return_tensors="pt")
        batch = batch.to(next(self.model.parameters()).device)
        start = batch.input_ids.shape[1]
        if start + self.max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("Prompt plus generation exceeds model context; no silent truncation")
        output = self.model.generate(
            **batch, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id,
            stopping_criteria=StoppingCriteriaList([EndOfList(self.tokenizer, start)]),
        )
        self.generated += len(sequences)
        texts = self.tokenizer.batch_decode(output[:, start:], skip_special_tokens=True)
        return [parse_sequence(text, self.dim, self.states) for text in texts]


def train_sft(model, tokenizer, pairs, *, steps, learning_rate, seed, lora=True):
    """One warm start only. No training gradients are used by the ES stage."""
    if not pairs or steps < 1:
        raise ValueError("SFT needs improving pairs and at least one training step")
    torch.manual_seed(seed)
    if lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["query_key_value"],
            task_type="CAUSAL_LM", bias="none",
        ))
    else:
        model.requires_grad_(True)
    device = next(model.parameters()).device
    encoded = []
    for source, target in pairs:
        text = prompt(source)
        prefix = tokenizer.encode(text, add_special_tokens=True)
        ids = tokenizer.encode(text + json.dumps(list(target)), add_special_tokens=True)
        n = next((i for i, (a, b) in enumerate(zip(prefix, ids)) if a != b), min(len(prefix), len(ids)))
        if tokenizer.eos_token_id is not None:
            ids.append(tokenizer.eos_token_id)
        if not 0 < n < len(ids) or len(ids) > model.config.max_position_embeddings:
            raise ValueError("SFT pair does not fit model context")
        encoded.append((ids, [-100] * n + ids[n:]))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    order = torch.Generator().manual_seed(seed)
    model.train()
    losses = []
    for step in range(steps):
        ids, labels = encoded[int(torch.randint(len(encoded), (1,), generator=order))]
        batch = torch.tensor([ids], device=device)
        loss = model(input_ids=batch, attention_mask=torch.ones_like(batch),
                     labels=torch.tensor([labels], device=device), use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite SFT loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 25 == 0:
            print(json.dumps({"phase": "sft", "step": step + 1, "loss": losses[-1]}), flush=True)
    if lora:
        model = model.merge_and_unload()
    model.eval()
    model.requires_grad_(False)
    return model, losses
