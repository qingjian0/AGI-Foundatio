"""Paired code/math development pilot with isolated A/B/C calls."""
import argparse
import itertools
import json
import operator
import re
import time
from pathlib import Path

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
       "==": operator.eq, "!=": operator.ne}
PUBLIC = ([2, 3], 2)


def tasks():
    for kind in ("first", "last", "count"):
        for target in OPS:
            yield "code", kind, target
    for kind in ("upper", "lower", "product"):
        for k in (2, 3, 4, 5):
            yield "math", kind, k


def body(kind):
    if kind == "count":
        return "len(hits)"
    return "hits[" + ("0" if kind == "first" else "-1") + "] if hits else -1"


def prompt(task):
    domain, kind, k = task
    if domain == "code":
        spec = {"first": "第一个匹配下标，无匹配返回 -1",
                "last": "最后一个匹配下标，无匹配返回 -1",
                "count": "匹配元素个数"}[kind]
        relation = {">=": "不小于", "<=": "不大于", "==": "等于", "!=": "不等于"}[k]
        return (f"给整数列表 a 和整数 t，匹配指元素{relation} t。函数应返回{spec}。"
                "下标从 0 开始。修复以下程序中的比较符号。只输出一个符号 < <= > >= == != 。\n"
                f"hits = [i for i, v in enumerate(a) if v > t]\nreturn {body(kind)}")
    claim = {"upper": f"x+y >= {2*k} 则 max(x,y) >= {k+1}",
             "lower": f"x+y <= {2*k} 则 min(x,y) <= {k-1}",
             "product": f"x*y >= {k*k} 则 x+y > {2*k}"}[kind]
    return f"找整数反例推翻命题，若 {claim}。0 <= x,y <= 10。仅输出两个空格分隔的整数 x y。"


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


def pair(answer):
    if re.fullmatch(r"-?[0-9]{1,6} +-?[0-9]{1,6}", answer):
        return tuple(map(int, answer.split()))
    return None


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


def feedback(task, answer):
    domain, kind, k = task
    if domain == "code":
        if answer not in OPS:
            return "比较符格式错误"
        want = reference(kind, k, *PUBLIC)
        got = execute(kind, answer, *PUBLIC)
        return "公开样例通过" if want == got else f"a=[2,3], t=2，期望 {want}，实际 {got}"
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
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if tuple(map(int, transformers.__version__.split(".")[:2])) < (4, 51):
        raise RuntimeError("Qwen3 needs transformers>=4.51 for this chat template")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                 trust_remote_code=False)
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
    if generate:
        initial, n, m = generate(base)
    else:
        correct = k if domain == "code" else "0 0"
        initial, n, m = (">" if index % 2 == 0 else correct), None, None
    row["A"] = {"raw": initial, "input_tokens": n, "output_tokens": m, "result": grade(task, initial.strip())}
    fb = feedback(task, initial.strip())
    row["feedback"] = fb
    for arm in ("B", "C"):
        instruction = "请复查初答，按原格式提交最终答案。"
        if arm == "C":
            instruction += "\n公开检查反馈：" + fb
        messages = base + [{"role": "assistant", "content": initial},
                           {"role": "user", "content": instruction}]
        start = time.perf_counter()
        if generate:
            answer, n, m = generate(messages)
        else:
            answer, n, m = (">" if (index + (arm == "C")) % 2 == 0 else
                            (k if domain == "code" else "0 0")), None, None
        row[arm] = {"raw": answer, "input_tokens": n, "output_tokens": m,
                    "seconds": time.perf_counter()-start, "instruction": instruction,
                    "result": grade(task, answer.strip())}
    return row


def summarize(rows):
    scores = [(r[a]["result"] == "pass" for a in "ABC") for r in rows]
    scores = [tuple(s) for s in scores]
    counts = dict(zip("ABC", map(sum, zip(*scores, strict=True)), strict=True))
    return dict(n=len(rows), correct=counts, only_B=sum(b and not c for _, b, c in scores),
                only_C=sum(c and not b for _, b, c in scores),
                delta_pp=100*(counts["C"]-counts["B"])/len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local model snapshot directory")
    parser.add_argument("--smoke", action="store_true", help="One item per domain")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate = local_model(args.model) if args.model else None
    rows = []
    with args.out.open("x", encoding="utf-8") as stream:
        for index, task in enumerate(tasks()):
            if args.smoke and index not in (0, 12):
                continue
            row = run(task, index, generate)
            row.update(mode="model" if generate else "fixture",
                       model=str(args.model) if generate else None)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            rows.append(row)
    print("model" if generate else "fixture")
    for domain in ("code", "math"):
        print(domain, summarize([r for r in rows if r["task"][0] == domain]))


if __name__ == "__main__":
    main()
