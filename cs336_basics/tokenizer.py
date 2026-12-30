from heapq import merge
from itertools import islice
from pathlib import Path
import pickle
from re import L
from typing import ItemsView, Iterable, Iterator
from mpmath.libmp.libmpi import MAX
import regex as re
from torch._refs import item
import numpy as np

from cs336_basics.bpe import merge_tokens
from tests import test_tokenizer

class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab.copy()
        self.merges = merges
        self.special_tokens = special_tokens or []

        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes in self.vocab.values():
                continue
            new_id = max(self.vocab, default=-1) + 1
            self.vocab[new_id] = token_bytes

        self.token_to_id = {token: id for id, token in self.vocab.items()}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def encode(self, text:str) -> list[int]:
        encode_id = []

        sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
        if self.special_tokens:
            pattern = "(" + "|".join(re.escape(t) for t in sorted_tokens) + ")"
            chunks = re.split(pattern, text)
        else:
            chunks = [text]

        # from text -> pre-tokenize
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        for chunk_text in chunks:
            if chunk_text in self.special_tokens:
                token_id = self.token_to_id.get(chunk_text.encode("utf-8"))
                encode_id.append(token_id)
                continue

            chunk_text_split = re.finditer(PAT, chunk_text)
            for text_split in chunk_text_split:
                text_group = text_split.group()
                token_group = tuple(bytes([b]) for b in text_group.encode("utf-8"))
                # check merge rank -> merge
                # get all the avaliable nerbor pair in the token_group

                while token_group:
                    available_pairs = []
                    for i in range(len(token_group) - 1):
                        pair = (token_group[i], token_group[i+1])
                        available_pairs.append(pair)
                    
                    lowest_rank = float("inf")
                    merge_pair = ()
                    for pair in available_pairs:
                        tmp_rank = self.merge_ranks.get(pair, float("inf"))
                        if tmp_rank < lowest_rank:
                            lowest_rank = tmp_rank
                            merge_pair = pair
                    
                    if lowest_rank == float("inf"): break # cant find merge pair anymore
                    
                    # find the lowest rank merge pair -> do merge
                    new_token_group = merge_tokens(token_group,merge_pair)
                    token_group = new_token_group
                
                # got the merged token group, now check ID
                for token in token_group:
                    id = self.token_to_id[token]
                    encode_id.append(id)
        return encode_id
                    

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for t in iterable:
            for token_id in self.encode(t):
                yield token_id
    

    def decode(self, ids: list[int]) -> str:
        token_bytes = b"".join(self.vocab[idx] for idx in ids)
        return token_bytes.decode("utf-8", errors="replace")
    

import random

def sample_documents(filepath, n=10):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    documents = text.split("<|endoftext|>")
    documents = [doc for doc in documents if doc.strip()]

    return random.sample(documents, n)

def compression_ratio(tokenizer, documents):
    total_bytes = 0
    total_tokens = 0

    for doc in documents:
        total_bytes += len(doc.encode("utf-8"))
        total_tokens += len(tokenizer.encode(doc))

    return total_bytes / total_tokens

import time

def measure_throughput(tokenizer, documents):
    total_bytes = sum(
        len(doc.encode("utf-8")) for doc in documents
    )

    total_tokens = 0

    start_time = time.perf_counter()

    for doc in documents:
        ids = tokenizer.encode(doc)
        total_tokens += len(ids)

    elapsed_time = time.perf_counter() - start_time

    return {
        "elapsed_seconds": elapsed_time,
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "bytes_per_second": total_bytes / elapsed_time,
        "tokens_per_second": total_tokens / elapsed_time,
        "MB_per_second": total_bytes / elapsed_time / 1e6,
    }

def iter_documents(file_path, chunk_size = 1024**2):
    separator = "<|endoftext|>"
    buffer = ""

    with open(file_path, "r", encoding="utf-8", newline="") as f:

        while True:
            chunk = f.read(chunk_size)

            if chunk == "":
                break

            buffer = buffer + chunk

            documents = buffer.split(separator)

            for doc in documents[:-1]:
                yield doc + separator

            buffer = documents[-1]

        if buffer != "":
            yield buffer



def tokenize_dataset(tokenizer, input_path, output_path, batch_size=1_000_000):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    documents = iter_documents(input_path)

    token_ids = tokenizer.encode_iterable(documents)
    with open(output_path, "wb") as f:
        while True:
            token_array = np.fromiter(
                islice(token_ids, batch_size),
                dtype=np.uint16
            )

            if token_array.size == 0:
                break

            token_array.tofile(f)

if __name__ == "__main__":
    ts_tokenizer = Tokenizer.from_files("artifacts/vocab.pkl", "artifacts/merges.pkl", ["<|endoftext|>"])
    # ts_docs = sample_documents("data/TinyStoriesV2-GPT4-valid.txt")

    # ts_docs = sample_documents("data/TinyStoriesV2-GPT4-valid.txt")
    # owt_docs = sample_documents("data/owt_valid.txt")

    # # ts_ratio = compression_ratio(ts_tokenizer, ts_docs)
    # # owt_ratio = compression_ratio(ts_tokenizer, owt_docs)
    # ts_results = measure_throughput(ts_tokenizer, ts_docs)
    # print("TinyStories:", ts_results)

    # print(f"TinyStories: {owt_ratio:.4f} bytes/token")
    tokenize_dataset(ts_tokenizer, "data/TinyStoriesV2-GPT4-valid.txt", "data/tinystories_valid.bin")
    tokenize_dataset(ts_tokenizer, "data/TinyStoriesV2-GPT4-train.txt", "data/tinystories_train.bin")
