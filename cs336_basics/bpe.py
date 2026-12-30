from hmac import new
import json
from pathlib import Path
import resource
import sys
import time
from unittest import result

from torch.xpu import memory
from cs336_basics import *
from cs336_basics.pretokenization_example import find_chunk_boundaries
import os
import regex as re
from collections import defaultdict
from multiprocessing import Pool

def calculate_pre_token_freq(input_path, start, end, special_token):
    pre_token_freq = {}
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
        # Run pre-tokenization on your chunk and store the counts for each pre-token

        if special_token:
            pattern = "|".join(re.escape(t) for t in special_token)
            chunks = re.split(pattern, text)
        else:
            chunks = [text]
        
        # use regex to get pre-token
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        for chunk in chunks:
            pre_tokens = re.finditer(PAT, chunk) # get pre-tokens
            for pre_token in pre_tokens:
                token = pre_token.group()
                token_bytes = tuple(bytes([b]) for b in token.encode("utf-8"))
                pre_token_freq[token_bytes] = pre_token_freq.get(token_bytes, 0) + 1
        
        return pre_token_freq
    
def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_token: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # 1. init vocab with 0-255 and special_tokens
    merged_pairs = []
    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_token:
        vocab[len(vocab)] = token.encode("utf-8")

    # 2. pre-tokenize
    pre_token_freq = {}
    # first use special token to split the input into chunks -> get the text after special token
    with open(input_path, "rb") as f:
        # text = f.read()
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        arg_list = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            arg_list.append((input_path, start, end, special_token))


    with Pool(processes=num_processes) as pool:
        results = pool.starmap(calculate_pre_token_freq, arg_list)

    for d in results:
        for key, count in d.items():
            pre_token_freq[key] = pre_token_freq.get(key, 0) + count
        
        

    # print(pre_token_freq)

    pair_freq = defaultdict(int)
    pair_to_token_group = defaultdict(set) 
    # !!!! the important part here is we maintain pre_token_freq, pair_freq, pair_to_token_group (the pair to token group mapping) together !!!
    
    for token_bytes, freq in pre_token_freq.items():
        for i in range(len(token_bytes) - 1):
            pair = (token_bytes[i], token_bytes[i + 1])
            pair_freq[pair] = pair_freq.get(pair, 0) + freq
            pair_to_token_group[pair].add(token_bytes)
    # print(pair_freq)


    while len(vocab) < vocab_size:
        if not pair_freq:
            break
        
        best_pair = max(pair_freq, key=lambda pair: (pair_freq[pair], pair))
        merged_pairs.append(best_pair) # record merges

        new_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = new_token # record new token

        # update the maintain table
        affected_token_groups = list(pair_to_token_group[best_pair]) # then only update the affected group

        updated_token_groups = []

        # delete the old one
        for token_group in affected_token_groups:
            freq = pre_token_freq.pop(token_group)

            remove_pairs(token_group, freq, pair_freq, pair_to_token_group)
            updated_token_groups.append((merge_tokens(token_group, best_pair), freq))


        # add new one
        for new_tokens, freq in updated_token_groups:
            pre_token_freq[new_tokens] = pre_token_freq.get(new_tokens, 0) + freq
            add_pairs(new_tokens, freq, pair_freq, pair_to_token_group)
            
    
    return vocab, merged_pairs


def merge_tokens(
    token_bytes: tuple[bytes, ...],
    best_pair: tuple[bytes, bytes]
) -> tuple[bytes, ...]:

    new_tokens = []
    i = 0

    while i < len(token_bytes):
        if token_bytes[i:i+2] == best_pair:
            new_tokens.append(best_pair[0] + best_pair[1])
            i += 2
        else:
            new_tokens.append(token_bytes[i])
            i += 1

    return tuple(new_tokens)


# update
def remove_pairs(
    token_bytes,
    freq,
    pair_freq,
    pair_to_token_group
):
    for i in range(len(token_bytes) - 1):
        pair = (token_bytes[i], token_bytes[i + 1])
        pair_freq[pair] -= freq
        pair_to_token_group[pair].discard(token_bytes)

        if pair_freq[pair] == 0:
            del pair_freq[pair]
            del pair_to_token_group[pair]
        
       

def add_pairs(
    token_bytes,
    freq,
    pair_freq,
    pair_to_token_group
):
    for i in range(len(token_bytes) - 1):
        new_pair = (token_bytes[i], token_bytes[i + 1])

        pair_freq[new_pair] += freq
        pair_to_token_group[new_pair].add(token_bytes)

      


if __name__ == "__main__":
    output_dir = Path("artifacts")
    output_dir.mkdir(exist_ok=True)
    vocab_path = output_dir / "vocab.pkl"
    merges_path = output_dir / "merges.pkl"
    report_path = output_dir / "report.md"


    special_token = ["<|endoftext|>"]
    path = "data/TinyStoriesV2-GPT4-train.txt"

    #cProfile
    # import cProfile
    # import pstats

    # profiler = cProfile.Profile()

    # t0 = time.perf_counter()

    # profiler.enable()

    # vocab, merges = train_bpe(path, 10000, special_token)

    # profiler.disable()

    # t1 = time.perf_counter()

    # # Print top 30 functions
    # stats = pstats.Stats(profiler)
    # stats.strip_dirs()
    # stats.sort_stats("cumulative")
    # stats.print_stats(30)

    # # Save profiling results
    # profiler.dump_stats("artifacts/bpe.prof")

    #line-profile
    # from line_profiler import LineProfiler

    # lp = LineProfiler()

    # # Functions you want to profile
    # lp.add_function(train_bpe)
    # lp.add_function(merge_tokens)
    # lp.add_function(remove_pairs)
    # lp.add_function(add_pairs)

    # t0 = time.perf_counter()

    # vocab, merges = lp.runcall(
    #     train_bpe, path, 10000, special_token
    # )

    # t1 = time.perf_counter()

    # lp.print_stats()

    # lp.dump_stats("artifacts/bpe.lprof")

    #train and write report
    t0 = time.perf_counter()
    vocab, merges = train_bpe(path, 10000, special_token)
    t1 = time.perf_counter()

    size_mb = os.path.getsize(path) / 1024**2
    minutes = (t1-t0) / 60
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory_mb = (
        memory / 1024**2
        if sys.platform == "darwin"
        else memory / 1024
    )

    import pickle

    with vocab_path.open("wb") as f:
        pickle.dump(vocab, f)

    with merges_path.open("wb") as f:
        pickle.dump(merges, f)

    longest_token = max(vocab.values(), key=len)
    s = longest_token.decode("utf-8", errors="replace")
    nbytes = len(longest_token)

    report = f"""# BPE Training Report
    - Data: {path} ({size_mb:.1f} MB)
    - vocab_size: {len(vocab)}
    - special_tokens: {special_token}
    - Wall time: {minutes:.2f} min
    - Peak memory (approx): {memory_mb}
    - vocab path: {vocab_path}
    - merges path: {merges_path}
    - Longest token: {repr(s)} ({nbytes} bytes)
    - Makes sense?
    """


    Path(report_path).write_text(report)

    # # print("Final vocab size:", len(vocab))
    # # print("Number of merges:", len(merges))
    # # print("Merges:", merges)