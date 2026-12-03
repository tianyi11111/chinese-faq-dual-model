"""Chinese tokenization and encoding using the original training vocabulary."""

import json
from dataclasses import dataclass
from pathlib import Path

import jieba


@dataclass(frozen=True)
class EncodingConfig:
    vocab_size: int
    max_len: int
    pad_id: int
    unk_id: int
    embedding_dim: int


class TextEncoder:
    def __init__(self, config: EncodingConfig, vocab: dict[str, int]):
        self.config = config
        self._vocab = vocab

    @classmethod
    def load(cls, config_path: Path, vocab_path: Path) -> "TextEncoder":
        config_data = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(config_data, dict):
            raise ValueError("config.json 必须是 JSON 对象。")
        fields = ("vocab_size", "max_len", "pad_id", "unk_id", "embedding_dim")
        if any(type(config_data.get(field)) is not int for field in fields):
            raise ValueError("config.json 的词表大小、长度、标记编号和嵌入维度必须为整数。")
        config = EncodingConfig(**{field: config_data[field] for field in fields})
        if (config.vocab_size < 2 or config.max_len < 1 or config.embedding_dim < 1
                or (config.pad_id, config.unk_id) != (0, 1)):
            raise ValueError("config.json 与原模型的序列或特殊标记格式不一致。")

        vocab = json.loads(vocab_path.read_text(encoding="utf-8-sig"))
        if (not isinstance(vocab, dict) or len(vocab) != config.vocab_size
                or vocab.get("<PAD>") != config.pad_id or vocab.get("<UNK>") != config.unk_id
                or any(type(index) is not int for index in vocab.values())
                or set(vocab.values()) != set(range(config.vocab_size))):
            raise ValueError("vocab.json 的词表大小、编号或特殊标记与配置不一致。")
        return cls(config, vocab)

    def encode(self, text: str) -> list[int]:
        config = self.config
        tokens = jieba.cut(str(text))
        ids = [
            self._vocab.get(token, config.unk_id)
            for token in tokens
        ][:config.max_len]
        return ids + [config.pad_id] * (config.max_len - len(ids))
