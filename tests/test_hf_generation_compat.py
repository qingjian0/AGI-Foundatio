from types import SimpleNamespace

from scripts.evaluate_hf_uagi025 import (
    configure_generation_tokenizer,
    prepare_generation_inputs,
)


class FakeTokenizer:
    def __init__(self, *, eos=None, unk=None, pad=None):
        self.eos_token_id = eos
        self.unk_token_id = unk
        self.pad_token_id = pad
        self.eos_token = "<eos>" if eos is not None else None
        self.unk_token = "<unk>" if unk is not None else None
        self._pad_token = "<pad>" if pad is not None else None
        self.added = 0

    @property
    def pad_token(self):
        return self._pad_token

    @pad_token.setter
    def pad_token(self, value):
        self._pad_token = value
        if value is None:
            self.pad_token_id = None
        elif value == self.eos_token:
            self.pad_token_id = self.eos_token_id
        elif value == self.unk_token:
            self.pad_token_id = self.unk_token_id

    def add_special_tokens(self, values):
        self.added += 1
        self.pad_token = values["pad_token"]
        self.pad_token_id = 99
        return 1


def test_configure_generation_tokenizer_uses_eos_as_pad():
    tokenizer = FakeTokenizer(eos=2)
    assert configure_generation_tokenizer(tokenizer) is False
    assert tokenizer.pad_token_id == 2


def test_configure_generation_tokenizer_falls_back_to_unknown_token():
    tokenizer = FakeTokenizer(unk=3)
    assert configure_generation_tokenizer(tokenizer) is False
    assert tokenizer.pad_token_id == 3


def test_configure_generation_tokenizer_adds_pad_only_as_last_resort():
    tokenizer = FakeTokenizer()
    assert configure_generation_tokenizer(tokenizer) is True
    assert tokenizer.pad_token_id == 99
    assert tokenizer.added == 1


def test_configure_generation_tokenizer_preserves_existing_pad():
    tokenizer = FakeTokenizer(pad=7)
    assert configure_generation_tokenizer(tokenizer) is False
    assert tokenizer.pad_token_id == 7


def test_prepare_generation_inputs_removes_token_type_ids():
    encoded = {
        "input_ids": SimpleNamespace(name="ids"),
        "attention_mask": SimpleNamespace(name="mask"),
        "token_type_ids": SimpleNamespace(name="segments"),
    }
    prepared = prepare_generation_inputs(encoded)
    assert set(prepared) == {"input_ids", "attention_mask"}
    assert prepared["input_ids"] is encoded["input_ids"]
