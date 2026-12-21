"""Train a structured key pointer on counterfactual retrieval examples.

Uses explicit id:value syntax and key extraction. This is a structured baseline.
"""
import json
import re

import torch
from torch import nn

from scripts.anc_counterfactual import counterfactual_pairs, score_pairs


def parse(prompt):
    records = re.findall(r"(id\d{4}):(\d{7})", prompt)
    query_text = re.sub(r"id\d{4}:\d{7}", "", prompt)
    query = re.search(r"id(\d{4})", query_text).group(1)
    return [(k[2:], v) for k, v in records], query


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4))

    def forward(self, matches):
        return matches @ self.weight

    def predict(self, prompt):
        records, query = parse(prompt)
        matches = self.weight.new_tensor([[a == b for a, b in zip(k, query)]
                                          for k, _ in records])
        return records[self(matches).argmax().item()][1]


def run(seed):
    torch.manual_seed(seed)
    model = Pointer()
    examples = list(counterfactual_pairs(seed, 128))
    matches, labels = [], []
    for prompt, target, *_ in examples:
        records, query = parse(prompt)
        matches.append([[a == b for a, b in zip(k, query)] for k, _ in records])
        labels.append(next(i for i, (_, v) in enumerate(records) if v == target))
    x = torch.tensor(matches, dtype=torch.float32)
    y = torch.tensor(labels)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    before = float(nn.functional.cross_entropy(model(x), y).detach())
    for _ in range(100):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = float(nn.functional.cross_entropy(model(x), y))
        held = list(counterfactual_pairs(seed + 10000, 256))
        result = score_pairs(held, model.predict)
    return {"seed": seed, "initial_loss": before, "final_loss": after, **result}


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (17, 29, 43):
        print(json.dumps(run(seed)), flush=True)
