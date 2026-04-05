#!/usr/bin/env python3
"""Generate CLI commands from natural language instructions."""
import argparse
import time

import torch

from tiny_llm.config import TinyLLMConfig
from tiny_llm.model import TinyLLM
from tiny_llm.tokenizer import TinyTokenizer


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model_from_ckpt(ckpt_path: str, tokenizer_path: str, device):
    tok = TinyTokenizer(tokenizer_path)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg_dict = ckpt.get("config", {})

    # Rebuild config safely
    cfg = TinyLLMConfig()
    for k, v in cfg_dict.items():
        setattr(cfg, k, v)

    # Make sure vocab / special IDs match tokenizer
    cfg.vocab_size = tok.vocab_size
    cfg.pad_token_id = tok.pad_token_id
    cfg.bos_token_id = tok.bos_token_id
    cfg.eos_token_id = tok.eos_token_id

    model = TinyLLM(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    return model, tok


def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
) -> int:
    """
    Sample next token from logits with temperature, top-k, and top-p (nucleus) sampling.
    
    Args:
        logits: Logits tensor of shape [vocab_size]
        temperature: Sampling temperature (higher = more random). Use 0.0 for greedy.
        top_k: If > 0, only sample from top k tokens
        top_p: If > 0, sample from smallest set of tokens with cumulative prob >= top_p
    
    Returns:
        Sampled token ID
    """
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1).item()
    
    # Apply temperature
    logits = logits / temperature
    
    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = float("-inf")
    
    # Top-p (nucleus) filtering
    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Keep at least one token
        sorted_indices_to_remove[..., 0] = False
        
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = float("-inf")
    
    # Sample from the filtered distribution
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


def generate_command(
    model,
    tok,
    instruction: str,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 0.0,
    use_cache: bool = True,
    device=None,
    verbose: bool = False,
):
    """
    Generate CLI command with KV caching and flexible sampling.

    Args:
        model: TinyLLM model
        tok: Tokenizer
        instruction: Natural language instruction
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0.0 = greedy)
        top_k: Top-k sampling parameter
        top_p: Top-p (nucleus) sampling parameter
        use_cache: Whether to use KV cache for faster generation
        device: Device to run on
        verbose: Print timing statistics
    """
    prompt = "<instruction>\n" + instruction.strip() + "\n\n<command>\n"
    prompt_ids = tok.sp.encode(prompt, out_type=int)

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    past_key_values = None
    
    start_time = time.time()
    tokens_generated = 0

    with torch.no_grad():
        for step in range(max_new_tokens):
            # Forward pass
            if use_cache and past_key_values is not None:
                # Only pass the new token
                model_output = model(
                    input_ids[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                logits, _, past_key_values = model_output
            else:
                model_output = model(input_ids, use_cache=use_cache)
                if use_cache:
                    logits, _, past_key_values = model_output
                else:
                    logits, _ = model_output
            
            # Sample next token
            next_logits = logits[:, -1, :].squeeze(0)  # [vocab_size]
            next_id = sample_token(next_logits, temperature, top_k, top_p)
            
            # Append to sequence
            next_token = torch.tensor([[next_id]], dtype=torch.long, device=device)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            tokens_generated += 1

            if next_id == tok.eos_token_id:
                break
    
    elapsed = time.time() - start_time
    
    if verbose and tokens_generated > 0:
        print(f"\n[Stats] Generated {tokens_generated} tokens in {elapsed:.2f}s")
        print(f"[Stats] {tokens_generated / elapsed:.1f} tokens/sec")
        print(f"[Stats] {1000 * elapsed / tokens_generated:.1f} ms/token")

    full_ids = input_ids[0].tolist()
    gen_ids = full_ids[len(prompt_ids) :]

    # Stop at EOS if present
    if tok.eos_token_id in gen_ids:
        eos_pos = gen_ids.index(tok.eos_token_id)
        gen_ids = gen_ids[:eos_pos]

    command = tok.decode(gen_ids).strip()
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Optional single instruction; if omitted, enters REPL mode.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 for greedy)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=0,
        help="Top-k sampling (0 to disable)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.0,
        help="Top-p/nucleus sampling (0.0 to disable)",
    )
    parser.add_argument(
        "--no_cache",
        action="store_true",
        help="Disable KV cache (slower)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print generation statistics",
    )
    args = parser.parse_args()

    device = get_device()
    print("Using device:", device)

    model, tok = build_model_from_ckpt(args.ckpt, args.tokenizer, device)

    if args.instruction is not None:
        cmd = generate_command(
            model,
            tok,
            args.instruction,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            use_cache=not args.no_cache,
            device=device,
            verbose=args.verbose,
        )
        print("Command:")
        print(cmd)
    else:
        # REPL mode
        print("Enter instructions (Ctrl+C to quit):")
        while True:
            try:
                instr = input("> ").strip()
                if not instr:
                    continue
                cmd = generate_command(
                    model,
                    tok,
                    instr,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    use_cache=not args.no_cache,
                    device=device,
                    verbose=args.verbose,
                )
                print(f"[command] {cmd}\n")
            except (KeyboardInterrupt, EOFError):
                print("\nBye.")
                break


if __name__ == "__main__":
    main()

