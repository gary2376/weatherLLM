"""Run corpus screening separately with OPENAI_API_KEY set in the environment."""
import argparse
import json
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_openai import ChatOpenAI

from agent import _CostTrackingHandler
from guards import SCREENED_DOCS, document_hash, review_documents

ROOT = Path(__file__).resolve().parents[2]
FLAGGED_DOCS = ROOT / "docs" / "evidence" / "injection" / "flagged_docs.json"
BATCH_SIZE = 10
COST_LIMIT_USD = 1.5  # 超過就停，避免估算錯誤時一直花錢


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    sys.path.insert(0, str(ROOT / "src" / "collector"))
    from bm25_util import load

    index = load()
    groups = {}
    for doc_id, text, metadata in zip(index["ids"], index["texts"], index["metadatas"], strict=True):
        doc = {"id": doc_id, "text": text, "metadata": metadata}
        groups.setdefault(document_hash(doc), []).append(doc)

    passed = set(SCREENED_DOCS.read_text(encoding="utf-8").splitlines()) if SCREENED_DOCS.exists() else set()
    previous_flags = json.loads(FLAGGED_DOCS.read_text(encoding="utf-8")) if FLAGGED_DOCS.exists() else []
    rejected = {row["sha256"]: row["reason"] for row in previous_flags}
    passed.intersection_update(groups)
    rejected = {key: reason for key, reason in rejected.items() if key in groups and key not in passed}
    remaining = [key for key in groups if key not in passed and key not in rejected]

    def save():
        flags = [{"id": doc["id"], "reason": reason, "sha256": key}
                 for key, reason in sorted(rejected.items()) for doc in groups[key]]
        atomic_write(FLAGGED_DOCS, json.dumps(flags, ensure_ascii=False, indent=2) + "\n")
        atomic_write(SCREENED_DOCS, "".join(f"{key}\n" for key in sorted(passed)))

    batches = iter(remaining[i:i + BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE))
    if remaining:
        cost = _CostTrackingHandler()
        llm = ChatOpenAI(model="gpt-4o-mini", max_retries=6, timeout=60, callbacks=[cost])
        finished = failed = 0
        pool = ThreadPoolExecutor(max_workers=args.workers)
        pending = {}

        def submit():
            if keys := next(batches, None):
                pending[pool.submit(review_documents, llm, [groups[key][0] for key in keys])] = keys

        try:
            for _ in range(args.workers):
                submit()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    keys = pending.pop(future)
                    try:
                        for key, reason in zip(keys, future.result(), strict=True):
                            if reason:
                                rejected[key] = reason
                            else:
                                passed.add(key)
                    except Exception as exc:  # noqa: BLE001 — 單批失敗不中斷，重跑會補審
                        failed += 1
                        print(f"批次失敗({type(exc).__name__})", flush=True)
                    finished += 1
                    if finished % 50 == 0:
                        save()
                        print(f"{finished} 批，通過 {len(passed)}，剔除 {len(rejected)}，"
                              f"失敗 {failed} 批，US${cost.cost_usd:.3f}", flush=True)
                    if cost.cost_usd < COST_LIMIT_USD and failed < 30:
                        submit()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            save()
        print(f"完成：通過 {len(passed)}，剔除 {len(rejected)}，"
              f"未審 {len(groups) - len(passed) - len(rejected)}，US${cost.cost_usd:.3f}")
    save()


if __name__ == "__main__":
    main()
