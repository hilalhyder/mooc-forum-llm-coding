"""Code posts with an open-weight model through vLLM (batched inference on a GPU machine).

Two ways to read out a rating:
  dist     one forward pass per post and dimension; records the model's probability for each digit
           from 1 to 7, i.e. a distribution over the scale
  samples  k sampled JSON answers per post, each with a stated confidence

runs/<name>/
  meta.json   run settings
  system.txt  the exact system prompt
  raw.jsonl   one line per post and sample, written after every chunk, so that an interrupted run
              can be resumed by repeating the same command
"""
import json
import math

from . import config, prompts

DIGITS = [str(k) for k in range(1, 8)]


def load_model(spec):
    from vllm import LLM
    return LLM(model=spec["model"], dtype="float16",  # T4 GPUs have no bfloat16
               tensor_parallel_size=spec["tp"], max_model_len=8192, gpu_memory_utilization=0.90,
               enable_prefix_caching=True,  # all requests share the system prompt
               seed=config.SEED, **spec.get("engine_kwargs", {}))


def _messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def dist_messages(system, text, dim):
    """The question of the distribution read-out: one dimension, answered with one digit."""
    return _messages(system, f"{prompts.user_message(text)}\n\nRate only {dim.upper()} for this post."
                             " Reply with a single digit from 1 to 7.")


def digit_token_ids(llm):
    tok = llm.get_tokenizer()
    ids = []
    for d in DIGITS:
        enc = tok.encode(d, add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"Digit {d!r} is not a single token for this tokenizer: {enc}")
        ids.append(enc[0])
    return ids


def dist_from_logprobs(step, digit_ids):
    """step: dict token_id -> Logprob for the first generated token. Returns the distribution over
    the seven digits and the total probability of the digits before renormalising."""
    lp = [step[t].logprob if t in step else -math.inf for t in digit_ids]
    mx = max(lp)
    w = [math.exp(x - mx) for x in lp]
    return [x / sum(w) for x in w], sum(math.exp(x) for x in lp)


def _done_keys(raw_path):
    if not raw_path.exists():
        return set()
    rows = map(json.loads, raw_path.read_text(encoding="utf-8").splitlines())
    return {(r["post_id"], r["sample"]) for r in rows if r["ok"]}


def _code_dist(llm, params, digit_ids, system, batch, chat_kw):
    convs = [dist_messages(system, r["text"], dim) for r in batch for dim in config.DIMS]
    outs = iter(llm.chat(convs, params, **chat_kw))
    for r in batch:
        out = {}
        for dim in config.DIMS:
            dist, mass = dist_from_logprobs(next(outs).outputs[0].logprobs[0], digit_ids)
            out[f"{dim}_dist"] = [round(p, 6) for p in dist]
            out[f"{dim}_mass"] = round(mass, 6)
        yield {"post_id": r["post_id"], "sample": 0, "ok": True, "output": out}


def _code_samples(llm, params, system, batch, chat_kw):
    outs = llm.chat([_messages(system, prompts.user_message(r["text"])) for r in batch], params, **chat_kw)
    for r, req in zip(batch, outs):
        for s, o in enumerate(req.outputs):
            try:
                res = {"ok": True, "output": json.loads(o.text)}
            except json.JSONDecodeError:
                res = {"ok": False, "error": f"bad_json: {o.text[:200]}"}
            yield {"post_id": r["post_id"], "sample": s, **res}


def run(name, model_key, strategy, posts, method="dist", samples=5, examples=None, llm=None, chunk=400):
    """llm: an already loaded model, to use it for several runs."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    spec, n = config.MODELS[model_key], 1 if method == "dist" else samples
    run_dir = config.RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    system = prompts.system_prompt(strategy, examples)
    meta = {"name": name, "model_key": model_key, **spec, "strategy": strategy, "method": method, "samples": n,
            "n_posts": len(posts), "fewshot_ids": [] if examples is None else list(examples["post_id"])}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (run_dir / "system.txt").write_text(system, encoding="utf-8")
    raw = run_dir / "raw.jsonl"
    done = _done_keys(raw)
    # A post with a missing sample is coded again, so that its samples always come from one request.
    todo = [r for _, r in posts.iterrows() if any((r["post_id"], s) not in done for s in range(n))]
    print(f"[{name}] {len(todo)} posts to code ({method})", flush=True)
    if not todo:
        return

    llm = llm or load_model(spec)
    chat_kw = {"chat_template_kwargs": spec.get("chat_kwargs"), "use_tqdm": True}
    if method == "dist":
        digit_ids = digit_token_ids(llm)
        params = SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=digit_ids,
                                structured_outputs=StructuredOutputsParams(choice=DIGITS))
    else:
        params = SamplingParams(n=n, temperature=1.0, max_tokens=300, seed=config.SEED,
                                structured_outputs=StructuredOutputsParams(json=prompts.output_schema()))
    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        rows = list(_code_dist(llm, params, digit_ids, system, batch, chat_kw) if method == "dist"
                    else _code_samples(llm, params, system, batch, chat_kw))
        with open(raw, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        print(f"  saved {start + len(batch)}/{len(todo)} posts", flush=True)
