"""端到端 RAG 评估模块 - 使用 RAGAS 框架评测知识库问答质量"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import get_settings
from src.agent.graph import create_agent
from src.agent.state import AgentState


def load_eval_dataset(eval_path: str | None = None) -> list[dict]:
    """加载评测数据集"""
    if eval_path is None:
        settings = get_settings()
        eval_path = str(Path(settings.eval_data_dir) / "test_qa.json")

    with open(eval_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_agent_on_dataset(dataset: list[dict]) -> list[dict]:
    """对评测数据集运行 Agent，收集回答和检索上下文

    Returns:
        包含 question, answer, contexts, ground_truth 的结果列表
    """
    agent = create_agent()
    results = []

    for i, item in enumerate(dataset):
        question = item["question"]
        ground_truth = item["ground_truth"]

        print(f"[{i + 1}/{len(dataset)}] {question}")

        try:
            initial_state: AgentState = {
                "messages": [],
                "query": question,
                "intent": "product_query",
                "documents": [],
                "answer": "",
                "generation_count": 0,
            }

            result = agent.invoke(initial_state)
            answer = result.get("answer", "")
            contexts = result.get("documents", [])

            results.append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
                "category": item.get("category", ""),
            })

            print(f"  回答: {answer[:80]}...")

        except Exception as e:
            print(f"  错误: {e}")
            results.append({
                "question": question,
                "answer": f"ERROR: {e}",
                "contexts": [],
                "ground_truth": ground_truth,
                "category": item.get("category", ""),
            })

    return results


def evaluate_with_ragas(results: list[dict]) -> dict:
    """使用 RAGAS 框架评估 RAG 质量

    评测维度：
    - faithfulness: 回答是否忠实于检索到的上下文
    - answer_relevancy: 回答与问题的相关性
    - context_precision: 检索到的上下文是否精确相关

    Returns:
        评测分数字典
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
        )

        eval_data = {
            "question": [r["question"] for r in results],
            "answer": [r["answer"] for r in results],
            "contexts": [r["contexts"] for r in results],
            "ground_truth": [r["ground_truth"] for r in results],
        }

        dataset = Dataset.from_dict(eval_data)

        scores = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
        )

        return dict(scores)

    except ImportError:
        print("RAGAS 依赖未安装，使用简化评估...")
        return _simple_evaluate(results)
    except Exception as e:
        print(f"RAGAS 评估失败: {e}，使用简化评估...")
        return _simple_evaluate(results)


def _simple_evaluate(results: list[dict]) -> dict:
    """简化评估（当 RAGAS 不可用时的备选方案）

    基于关键词匹配计算基本指标
    """
    total = len(results)
    if total == 0:
        return {"answer_rate": 0, "keyword_match_rate": 0}

    answered = sum(1 for r in results if r["answer"] and "ERROR" not in r["answer"])
    keyword_matches = 0

    for r in results:
        gt_keywords = set(r["ground_truth"].replace("。", "").replace("，", "").split())
        answer_text = r["answer"]
        matched = sum(1 for kw in gt_keywords if kw in answer_text and len(kw) > 1)
        if matched / max(len(gt_keywords), 1) > 0.3:
            keyword_matches += 1

    return {
        "answer_rate": answered / total,
        "keyword_match_rate": keyword_matches / total,
        "total_questions": total,
        "answered_questions": answered,
    }


def generate_report(results: list[dict], scores: dict) -> str:
    """生成评测报告"""
    report = []
    report.append("=" * 60)
    report.append("农副产品 AI 客服系统 - 端到端评测报告")
    report.append("=" * 60)

    report.append("\n## 总体指标\n")
    for key, value in scores.items():
        if isinstance(value, float):
            report.append(f"  {key}: {value:.4f}")
        else:
            report.append(f"  {key}: {value}")

    report.append(f"\n## 按类别统计\n")
    categories = {}
    for r in results:
        cat = r.get("category", "其他")
        if cat not in categories:
            categories[cat] = {"total": 0, "answered": 0}
        categories[cat]["total"] += 1
        if r["answer"] and "ERROR" not in r["answer"]:
            categories[cat]["answered"] += 1

    for cat, stats in sorted(categories.items()):
        rate = stats["answered"] / max(stats["total"], 1)
        report.append(f"  {cat}: {stats['answered']}/{stats['total']} ({rate:.0%})")

    report.append(f"\n## 详细结果\n")
    for i, r in enumerate(results, 1):
        report.append(f"--- 问题 {i} [{r.get('category', '')}] ---")
        report.append(f"Q: {r['question']}")
        report.append(f"A: {r['answer'][:200]}")
        report.append(f"GT: {r['ground_truth'][:200]}")
        report.append("")

    return "\n".join(report)


def main():
    """运行完整评测流程"""
    print("加载评测数据集...")
    dataset = load_eval_dataset()
    print(f"共 {len(dataset)} 条评测数据\n")

    print("运行 Agent 回答问题...")
    results = run_agent_on_dataset(dataset)

    print("\n评估回答质量...")
    scores = evaluate_with_ragas(results)

    report = generate_report(results, scores)
    print("\n" + report)

    # 保存报告
    settings = get_settings()
    report_path = Path(settings.eval_data_dir) / "eval_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print(f"\n报告已保存到: {report_path}")

    # 保存详细结果
    results_path = Path(settings.eval_data_dir) / "eval_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"详细结果已保存到: {results_path}")


if __name__ == "__main__":
    main()
