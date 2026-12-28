"""Paired code/math development pilot. Default responses are scripted fixtures."""
import argparse
import importlib
import itertools
import json
import math
import operator
import re
import time
from pathlib import Path

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
       "==": operator.eq, "!=": operator.ne}
def public_cases():
    """Small, visible cases used to return one actionable failing example."""
    for value in (2, 3, 4):
        yield [value], 3


def tasks():
    for kind in ("first", "last", "count"):
        for target in (">=", "<=", "==", "!="):
            yield "code", kind, target
    for kind in ("upper", "lower", "product"):
        for k in (2, 3, 4, 5):
            yield "math", kind, k


def prompt(task):
    domain, kind, k = task
    if domain == "code":
        spec = {"first": "第一个匹配下标，无匹配返回 -1",
                "last": "最后一个匹配下标，无匹配返回 -1",
                "count": "匹配元素个数"}[kind]
        relation = {">=": "不小于", "<=": "不大于", "==": "等于", "!=": "不等于"}[k]
        return (f"给整数列表 a 和整数 t，匹配指元素{relation} t。函数应返回{spec}。"
                "下标从 0 开始。修复以下程序中的比较符号。只输出一个符号 < <= > >= == != 。\n"
                f"hits = [i for i, v in enumerate(a) if v > t]\n"
                f"return {body(kind)}")
    if kind == "easy":
        return f"找整数反例推翻命题，若 x+y >= {k} 则 x+y >= {k+6}。0 <= x,y <= 10。仅输出两个空格分隔的整数 x y。"
    claim = {"upper": f"x+y >= {2*k} 则 max(x,y) >= {k+1}",
             "lower": f"x+y <= {2*k} 则 min(x,y) <= {k-1}",
             "product": f"x*y >= {k*k} 则 x+y > {2*k}"}[kind]
    return f"找整数反例推翻命题，若 {claim}。0 <= x,y <= 10。仅输出两个空格分隔的整数 x y。"


def body(kind):
    if kind == "count":
        return "len(hits)"
    return "hits[" + ("0" if kind == "first" else "-1") + "] if hits else -1"


def execute(kind, op, a, t):
    hits = [i for i, v in enumerate(a) if OPS[op](v, t)]
    if kind == "count":
        return len(hits)
    return hits[0 if kind == "first" else -1] if hits else -1


def reference(kind, target, a, t):
    hits = [i for i, value in enumerate(a) if OPS[target](value, t)]
    if kind == "count":
        return len(hits)
    return hits[0 if kind == "first" else -1] if hits else -1


def math_values(kind, k):
    if kind == "easy":
        yield from ((x, y) for x in range(11) for y in range(11) if k <= x+y < k+6)
        return
    for x in range(11):
        for y in range(11):
            premise, conclusion = {
                "upper": (x+y >= 2*k, max(x, y) >= k+1),
                "lower": (x+y <= 2*k, min(x, y) <= k-1),
                "product": (x*y >= k*k, x+y > 2*k),
            }[kind]
            if premise and not conclusion:
                yield x, y


def pair(answer):
    if re.fullmatch(r"-?[0-9]{1,6} +-?[0-9]{1,6}", answer):
        return tuple(map(int, answer.split()))
    return None


def feedback(task, answer):
    domain, kind, k = task
    if domain == "code":
        if answer not in OPS:
            return "比较符格式错误"
        for values, threshold in public_cases():
            want = reference(kind, k, values, threshold)
            got = execute(kind, answer, values, threshold)
            if want != got:
                return (f"公开样例 a={values}, t={threshold}，"
                        f"期望 {want}，实际 {got}")
        return "公开样例全部通过"
    xy = pair(answer)
    if xy is None:
        return "格式错误"
    x, y = xy
    if not (0 <= x <= 10 and 0 <= y <= 10):
        return "越界"
    premise, conclusion = {
        "easy": (x+y >= k, x+y >= k+6),
        "upper": (x+y >= 2*k, max(x, y) >= k+1),
        "lower": (x+y <= 2*k, min(x, y) <= k-1),
        "product": (x*y >= k*k, x+y > 2*k),
    }[kind]
    if not premise:
        return "前提未满足"
    return "结论仍成立" if conclusion else "公开检查通过"


def grade(task, answer):
    domain, kind, k = task
    if domain == "math":
        xy = pair(answer)
        if xy is None:
            return "format"
        x, y = xy
        if x not in range(11) or y not in range(11):
            return "bounds"
        return "pass" if xy in set(math_values(kind, k)) else "invalid_counterexample"
    if answer not in OPS:
        return "format"
    for size in range(4):
        for a in itertools.product((-1, 0, 1), repeat=size):
            for t in (-1, 0, 1):
                if execute(kind, answer, a, t) != reference(kind, k, a, t):
                    return "hidden_mismatch"
    return "pass"


def calibration_tasks():
    yield from tasks()
    for k in range(2, 6):
        yield "math", "easy", k


def choices(task):
    if task[0] == "code":
        return list(OPS)
    return [f"{x} {y}" for x in range(11) for y in range(11)]


def local_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    @torch.inference_mode()
    def generate(messages, allowed=None):
        raw = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        inputs = tokenizer(raw, add_special_tokens=False, return_tensors="pt").to(model.device)
        n = inputs.input_ids.shape[1]
        if n > 1024:
            raise ValueError("Input exceeds development budget")
        options = {}
        if allowed is not None:
            trie = {}
            for answer in allowed:
                ids = tokenizer.encode(answer, add_special_tokens=False)
                if not ids or len(ids) >= 256 or tokenizer.decode(ids) != answer:
                    raise ValueError("Cannot encode allowed answer exactly")
                for i, token in enumerate(ids + [tokenizer.eos_token_id]):
                    trie.setdefault(tuple(ids[:i]), set()).add(token)

            def next_tokens(batch, sequence):
                return sorted(trie[tuple(sequence[n:].tolist())])

            options["prefix_allowed_tokens_fn"] = next_tokens
        output = model.generate(**inputs, do_sample=False, max_new_tokens=256, **options)[0, n:]
        return tokenizer.decode(output, skip_special_tokens=True), n, len(output)

    return generate


def run(task, index, generate, *, render=prompt, diagnose=feedback, score=grade, constrain=None):
    domain, _kind, k = task
    base = [{"role": "user", "content": render(task)}]
    row = {"task": task, "prompt": base[0]["content"]}

    def ask(arm, messages):
        start = time.perf_counter()
        if generate:
            raw, n, m = generate(messages, constrain(task)) if constrain else generate(messages)
        else:
            # Known answers exercise scoring only. Never sent to the model.
            good = k if domain == "code" else f"{k} {k}"
            bad = ">" if domain == "code" else "0 0"
            raw, n, m = (good if (index + "ABC".index(arm)) % 2 else bad), None, None
        row[arm] = {"raw": raw, "input_tokens": n, "output_tokens": m,
                        "seconds": time.perf_counter()-start}
        return raw

    initial = ask("A", base)
    started = time.perf_counter()
    row["feedback"] = diagnose(task, initial.strip())
    row["feedback_seconds"] = time.perf_counter() - started
    for arm in (("C", "B") if index % 2 else ("B", "C")):
        instruction = "请复查初答，按原格式提交最终答案。"
        if arm == "C":
            instruction += "\n公开检查反馈：" + row["feedback"]
        messages = base + [{"role": "assistant", "content": initial},
                           {"role": "user", "content": instruction}]
        row[arm + "_instruction"] = instruction
        ask(arm, messages)
    for arm in "ABC":
        row[arm]["result"] = score(task, row[arm]["raw"].strip())
    return row


def paired_difference(rows, scores, control):
    """Pointwise 95% Hoeffding bounds assuming independent template groups.

    Variants of one template may be arbitrarily dependent. The target is
    the task-weighted mean for this design, not generalization to new tasks.
    """
    groups = {}
    wins = losses = 0
    for row, score in zip(rows, scores, strict=True):
        key = tuple(row["task"][:2])
        groups[key] = groups.get(key, 0) + 1
        wins += score[2] and not score[control]
        losses += score[control] and not score[2]
    n = len(rows)
    delta = 100 * (wins - losses) / n
    radius = 100 * math.sqrt(2 * math.log(40) * sum((k / n) ** 2 for k in groups.values()))
    return {
        "wins": wins, "losses": losses, "delta_pp": delta,
        "templates": len(groups),
        "hoeffding_95_pp": [max(-100, delta - radius), min(100, delta + radius)],
    }


def summarize(rows):
    scores = [tuple(r[a]["result"] == "pass" for a in "ABC") for r in rows]
    n = len(scores)
    if not n:
        return {"n": 0}
    counts = dict(zip("ABC", map(sum, zip(*scores, strict=True)), strict=True))
    right = counts["A"]
    wrong = n - right
    transitions = {}
    for i, arm in enumerate("BC", 1):
        fixed = sum(not s[0] and s[i] for s in scores)
        broken = sum(s[0] and not s[i] for s in scores)
        transitions[arm] = {
            "fixed": fixed, "broken": broken,
            "correction_rate": fixed / wrong if wrong else None,
            "regression_rate": broken / right if right else None,
        }
    comparisons = {f"C_vs_{arm}": paired_difference(rows, scores, i)
                   for i, arm in enumerate("AB")}
    return {
        "transitions": transitions, "n": n, "correct": counts,
        "accuracy": {arm: count / n for arm, count in counts.items()},
        "paired": comparisons,
        "only_B": comparisons["C_vs_B"]["losses"],
        "only_C": comparisons["C_vs_B"]["wins"],
        "delta_pp": comparisons["C_vs_B"]["delta_pp"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local Qwen3 snapshot directory")
    parser.add_argument("--smoke", action="store_true", help="One item per domain")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--constrained", action="store_true")
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--adapter", help="Trusted module providing optional hook functions")
    args = parser.parse_args()
    if args.constrained and not args.model:
        parser.error("constrained decoding requires --model")
    adapter = importlib.import_module(args.adapter) if args.adapter else None
    factory = getattr(adapter, "local_model", local_model)
    generate = factory(args.model) if args.model else None
    suite = getattr(adapter, "tasks", calibration_tasks if args.calibration else tasks)
    if args.calibration and hasattr(adapter, "tasks"):
        parser.error("choose either custom tasks or calibration")
    hooks = {"render": getattr(adapter, "prompt", prompt),
                 "diagnose": getattr(adapter, "feedback", feedback),
                 "score": getattr(adapter, "grade", grade),
                 "constrain": getattr(adapter, "choices", choices) if args.constrained else None}
    seen = set()
    mode = "model" if generate else "fixture"
    rows = []
    with args.out.open("x", encoding="utf-8") as stream:
        for task in suite():
            if args.smoke and task[0] in seen:
                continue
            seen.add(task[0])
            row = run(task, len(rows), generate, **hooks)
            row.update(adapter=args.adapter, constrained=args.constrained, calibration=args.calibration)
            row.update(mode=mode, model=str(args.model) if generate else None)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
    print(mode)
    primary = [r for r in rows if not (args.calibration and tuple(r["task"][:2]) == ("math", "easy"))]
    print("overall", summarize(primary))
    for domain in sorted(seen):
        subset = [r for r in rows if r["task"][0] == domain]
        if args.calibration and domain == "math":
            if not args.smoke:
                print("easy", summarize([r for r in subset if r["task"][1] == "easy"]))
            subset = [r for r in subset if r["task"][1] != "easy"]
        print(domain, summarize(subset))


if __name__ == "__main__":
    main()

