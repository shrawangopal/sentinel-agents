import argparse
from .pipeline import run_pipeline

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=str, default="data/docs", help="Folder of .md/.txt files")
    ap.add_argument("--question", type=str, required=True, help="Question to ask")
    ap.add_argument("--no-rebuild", action="store_true", help="Skip rebuilding the index if it exists")
    args = ap.parse_args()

    res = run_pipeline(args.docs, args.question, force_rebuild_index=not args.no_rebuild)

    if not res["ok"]:
        print("FAILED:", res.get("notes") or res.get("error"))
        print(res.get("final_answer", ""))
        return

    print(res["final_answer"])
    print("\nArtifacts:")
    for k, v in res["artifacts"].items():
        print(f"- {k}: {v}")

if __name__ == "__main__":
    main()
