from pathlib import Path
import json

# 读取原始检索数据，检查 ID 对应关系
root = Path("/scratch/wen.sit/token-depth")
data_dir = root / "data/LongEmbed/narrativeqa"

def read_jsonl(name):
    with (data_dir / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

corpus = read_jsonl("corpus.jsonl")
queries = read_jsonl("queries.jsonl")
qrels = read_jsonl("qrels.jsonl")
docs = {row["doc_id"]: row for row in corpus}
query_map = {row["qid"]: row for row in queries}
labeled = {row["qid"] for row in qrels}
checks = {
    "duplicate_document_ids": len(corpus) - len(docs),
    "duplicate_query_ids": len(queries) - len(query_map),
    "missing_query_ids": len({r["qid"] for r in qrels if r["qid"] not in query_map}),
    "missing_document_ids": len({r["doc_id"] for r in qrels if r["doc_id"] not in docs}),
    "queries_without_labels": len(set(query_map) - labeled),
    "empty_documents": sum(not r["text"].strip() for r in corpus),
    "empty_queries": sum(not r["text"].strip() for r in queries),
}
report = {"counts": {"documents": len(corpus), "queries": len(queries), "qrels": len(qrels)}, "checks": checks}
print("=== Data Consistency Check ===")
print(json.dumps(report, indent=2))
(root / "data_check_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

# 展示一个由相关性标注连接的问题和文档
example = next((r for r in qrels if r["qid"] in query_map and r["doc_id"] in docs), None)
if example:
    print("\n=== Example Query-Document Pair ===")
    print("Query ID:", example["qid"])
    print("Query:", query_map[example["qid"]]["text"])
    print("Relevant document ID:", example["doc_id"])
    print("Document preview:", docs[example["doc_id"]]["text"][:500])
if any(checks.values()):
    raise SystemExit("DATA_CHECK_FAILED: Review data_check_report.json")
print("DATA_CHECK_PASSED")
