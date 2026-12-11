"""Registry of source datasets: where they live, their license, and what we may use them for.

`use` is a hard rule, not a hint:
  train -> may be used for training (license allows commercial model release)
  eval  -> evaluation only; never mix into training data
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    license: str
    use: str  # "train" | "eval"
    kind: str  # "twochannel" | "clips" | "asr" | "benchmark"
    allow_patterns: tuple[str, ...] = field(default=())


SOURCES: tuple[Source, ...] = (
    Source("oto-141h", "otoearth/otoSpeech-full-duplex-processed-141h", "CC-BY-4.0", "train", "twochannel"),
    Source("oto-280h", "otoearth/otoSpeech-full-duplex-280h", "CC-BY-4.0", "train", "twochannel"),
    Source("oto-task-20h", "otoearth/otoSpeech-full-duplex-task-oriented-20h", "CC-BY-4.0", "train",
           "twochannel", ("data/*", "README.md")),
    Source("oto-task-v2", "otoearth/otoSpeech-full-duplex-task-oriented-v2", "CC-BY-4.0", "train",
           "twochannel", ("data/*", "README.md")),
    Source("smartturn-train", "pipecat-ai/smart-turn-data-v3.2-train", "CC-BY-4.0", "train", "clips"),
    Source("smartturn-test", "pipecat-ai/smart-turn-data-v3.2-test", "CC-BY-4.0", "eval", "clips"),
    Source("indicvoices-hi", "ai4bharat/IndicVoices", "CC-BY-4.0", "train", "asr", ("hindi/*", "README.md")),
    # TurnBench data is NonCommercial (Mundo Dataset Public License v1.0): evaluation only.
    Source("turnbench-dev", "mundo-ai/turn-benchmark-dev", "Mundo-DPL-1.0 (NC)", "eval", "benchmark"),
    Source("turnbench-test", "mundo-ai/turn-benchmark-test", "Mundo-DPL-1.0 (NC)", "eval", "benchmark"),
)

BY_NAME = {s.name: s for s in SOURCES}
