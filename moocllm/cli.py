"""Command line entry point:  python -m moocllm <command> --dataset <stanford|upenn> ...

  prepare  read the released data file and split it -> data/<dataset>_split.csv
  run      code posts with a language model -> runs/<name>/  (needs vLLM and a GPU; resumable)
  report   calibrate finished test runs and evaluate them -> results/<dataset>/

Stanford is split into 500 development posts, 3,000 test posts and a training pool. UPenn is an
external test set: calibration, few-shot examples and baselines all come from Stanford.
"""
import argparse

from . import config, data, prompts, report, vllm_runner


def main():
    p = argparse.ArgumentParser(prog="moocllm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare")
    a.add_argument("--csv", required=True, help="stanford: stanfordMOOCForumPostsSet.txt; upenn: All_Courses_REDACTED_CODED.csv")
    a.add_argument("--force", action="store_true", help="overwrite an existing split (finished runs refer to its post ids)")

    b = sub.add_parser("run")
    b.add_argument("--model", required=True, choices=list(config.MODELS))
    b.add_argument("--strategy", required=True, choices=prompts.STRATEGIES)
    b.add_argument("--split", default="dev", choices=["dev", "test"])
    b.add_argument("--method", default="dist", choices=["dist", "samples"], help="distribution read-out or sampled answers")
    b.add_argument("--samples", type=int, default=5, help="answers per post for --method samples")
    b.add_argument("--limit", type=int, help="only the first N posts (for a trial)")

    c = sub.add_parser("report")
    c.add_argument("--runs", nargs="+", required=True, help="names of finished test runs")

    for q in (a, b, c):
        q.add_argument("--dataset", required=True, choices=["stanford", "upenn"])
    args = p.parse_args()

    if args.cmd == "prepare":
        path = data.split_file(args.dataset)
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists, and finished runs refer to its post ids. Use --force to replace it.")
        df = data.split(data.load_stanford(args.csv)) if args.dataset == "stanford" else data.load_upenn(args.csv)
        path.parent.mkdir(exist_ok=True)
        df.to_csv(path, index=False)
        print(df.groupby(["split", "domain"]).size().unstack(fill_value=0))
        print(f"Saved {len(df)} posts -> {path}")

    elif args.cmd == "run":
        df = data.load_split(args.dataset)
        posts = df[df["split"] == args.split]
        posts = posts.head(args.limit) if args.limit else posts
        examples = data.fewshot_examples(data.load_split("stanford")) if args.strategy == "fewshot" else None
        name = f"{args.dataset}_{args.model}_{args.strategy}_{args.split}_{args.method}"
        vllm_runner.run(name, args.model, args.strategy, posts, args.method, args.samples, examples)

    else:
        report.build(data.load_split(args.dataset), args.runs, config.RESULTS_DIR / args.dataset, data.load_split("stanford"))


if __name__ == "__main__":
    main()
