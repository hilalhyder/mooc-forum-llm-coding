"""Does the model answer with a digit when it is not forced to?

The distribution read-out restricts decoding to the digits 1 to 7, so its output cannot show whether the
model wanted to answer with a digit. Here the same prompts (first 40 development posts, three dimensions)
are run without the restriction, and the total probability of the seven digits at the first output
position is recorded.

    python -m analysis.digit_mass qwen9b   ->  results/digit_mass/qwen9b.json   (GPU)
"""
import json
import sys

import numpy as np

from moocllm import config, data, prompts, vllm_runner

N_POSTS = 40


def main(model_key):
    from vllm import SamplingParams
    stanford, spec = data.load_split("stanford"), config.MODELS[model_key]
    posts = stanford[stanford["split"] == "dev"].head(N_POSTS)
    system = prompts.system_prompt("fewshot", data.fewshot_examples(stanford))
    llm = vllm_runner.load_model(spec)
    ids = vllm_runner.digit_token_ids(llm)
    convs = [vllm_runner.dist_messages(system, text, d) for text in posts["text"] for d in config.DIMS]
    outs = llm.chat(convs, SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=ids), chat_template_kwargs=spec.get("chat_kwargs"))
    mass = [vllm_runner.dist_from_logprobs(o.outputs[0].logprobs[0], ids)[1] for o in outs]
    summary = {"model": spec["model"], "n": len(mass), "digit_mass_mean": float(np.mean(mass)), "digit_mass_min": float(np.min(mass))}
    out = config.RESULTS_DIR / "digit_mass"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model_key}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main(sys.argv[1])
