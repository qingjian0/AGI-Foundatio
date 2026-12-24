"""Paired code/math development pilot. Default responses are scripted fixtures."""
import argparse
import itertools
import json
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


def local_model(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    @torch.inference_mode()
    def generate(messages):
        raw = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        inputs = tokenizer(raw, add_special_tokens=False, return_tensors="pt").to(model.device)
        n = inputs.input_ids.shape[1]
        if n > 1024:
            raise ValueError("Input exceeds development budget")
        output = model.generate(**inputs, do_sample=False, max_new_tokens=256)[0, n:]
        return tokenizer.decode(output, skip_special_tokens=True), n, len(output)

    return generate


def run(task, index, generate):
    domain, kind, k = task
    base = [{"role": "user", "content": prompt(task)}]
    row = {"task": task, "prompt": base[0]["content"]}

    def ask(arm, messages):
        start = time.perf_counter()
        if generate:
            raw, n, m = generate(messages)
        else:
            # Known answers exercise scoring only. Never sent to the model.
            good = k if domain == "code" else f"{k} {k}"
            bad = ">" if domain == "code" else "0 0"
            raw, n, m = (good if (index + "ABC".index(arm)) % 2 else bad), None, None
        row[arm] = dict(raw=raw, input_tokens=n, output_tokens=m,
                        seconds=time.perf_counter()-start)
        return raw

    initial = ask("A", base)
    started = time.perf_counter()
    row["feedback"] = feedback(task, initial.strip())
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
        row[arm]["result"] = grade(task, row[arm]["raw"].strip())
    return row


def summarize(rows):
    scores = [tuple(r[a]["result"] == "pass" for a in "ABC") for r in rows]
    counts = dict(zip("ABC", map(sum, zip(*scores, strict=True)), strict=True))
    transitions = {}
    for i, arm in enumerate("BC", 1):
        transitions[arm] = dict(fixed=sum(not s[0] and s[i] for s in scores),
                                broken=sum(s[0] and not s[i] for s in scores))
    return dict(transitions=transitions, n=len(rows), correct=counts, only_B=sum(b and not c for _, b, c in scores),
                only_C=sum(c and not b for _, b, c in scores),
                delta_pp=100*(counts["C"]-counts["B"])/len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local Qwen3 snapshot directory")
    parser.add_argument("--smoke", action="store_true", help="One item per domain")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate = local_model(args.model) if args.model else None
    mode = "model" if generate else "fixture"
    rows = []
    with args.out.open("x", encoding="utf-8") as stream:
        for i, task in enumerate(tasks()):
            if args.smoke and i not in (0, 12):
                continue
            row = run(task, len(rows), generate)
            row.update(mode=mode, model=str(args.model) if generate else None)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
    print(mode)
    for domain in ("code", "math"):
        print(domain, summarize([r for r in rows if r["task"][0] == domain]))


if __name__ == "__main__":
    main()

