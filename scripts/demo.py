from sentinel_agents.pipeline import run_pipeline

if __name__ == "__main__":
    q = "Explain what a bi-encoder is and how InfoNCE helps retrieval."
    res = run_pipeline("data/docs", q, force_rebuild_index=True)
    print(res["final_answer"])

