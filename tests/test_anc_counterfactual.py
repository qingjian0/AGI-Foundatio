from scripts.anc_counterfactual import counterfactual_pairs, score_pairs


def lookup(prompt):
    import re
    keys = dict(re.findall(r"(id\d{4}):(\d{7})", prompt))
    rest = re.sub(r"id\d{4}:\d{7}", "", prompt)
    return keys[re.search(r"id\d{4}", rest).group()]


def test_counterfactual_binding():
    for seed in (17, 29, 43):
        pairs = list(counterfactual_pairs(seed, 128))
        assert score_pairs(pairs, lookup)["pairs_correct"] == 128
        assert score_pairs(pairs, lambda p: "0000000")["pairs_correct"] == 0
