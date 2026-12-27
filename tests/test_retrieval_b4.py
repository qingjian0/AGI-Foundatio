from __future__ import annotations

import pytest
import torch

from agi_ai.retrieval_segments import parse_retrieval_prompt
from scripts.run_retrieval_b4 import FactSegmentedHeads, _rename_keys
from agi_ai.benchmark import TaskExample
