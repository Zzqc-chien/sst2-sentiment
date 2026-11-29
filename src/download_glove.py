"""Download one official GloVe ZIP member with range requests and CRC checks.

Example:
python src/download_glove.py --archive-url https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip --member glove.6B.300d.txt

The updated Dolma archive's actual member name is
``dolma_300_2024_1.2M.100_combined.txt``; its vectors are 300-dimensional.
After download, use ``--filter-source PATH --asset dolma300 --dimension 300``
to copy original training-vocabulary rows into a small, separately hashed file.

The source vector file is retained in full. No task vocabulary or held-out text
participates in downloading, extraction, or integrity verification.
"""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import time
import urllib.request
import zipfile
import zlib


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable archive reader for ZIP directory metadata."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=45) as response:
            self.size = int(response.headers["Content-Length"])
            self.resolved_url = response.geturl()
            self.etag = response.headers.get("ETag")
            self.last_modified = response.headers.get("Last-Modified")

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError("Negative archive offset")
        return self.position

    def read(self, size=-1):
        if self.position >= self.size or size == 0:
            return b""
        end = self.size - 1 if size < 0 else min(self.size - 1, self.position + size - 1)
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with urllib.request.urlopen(request, timeout=45) as response:
            if response.status != 206:
                raise ValueError("Source server did not honor the ZIP byte-range request")
            data = response.read()
        if len(data) != end - self.position + 1:
            raise ValueError("Incomplete archive metadata response")
        self.position += len(data)
        return data


def download_member(url, member_name, output_dir):
    archive = HTTPRangeFile(url)
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        if member_name is None:
            return [{"member": item.filename, "compressed_bytes": item.compress_size,
                     "uncompressed_bytes": item.file_size} for item in members]
        member = zipped.getinfo(member_name)
    if member.compress_type not in {zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED}:
        raise ValueError("Only stored or raw-DEFLATE GloVe ZIP members are supported")
    if member.flag_bits & 1:
        raise ValueError("Encrypted archive member is not supported")
    archive.seek(member.header_offset)
    local_header = archive.read(30)
    fields = struct.unpack("<IHHHHHIIIHH", local_header)
    if fields[0] != 0x04034B50:
        raise ValueError("Invalid member local header")
    start = member.header_offset + 30 + fields[-2] + fields[-1]
    end = start + member.compress_size - 1
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / Path(member.filename).name
    temporary = target.with_name(target.name + ".partial")
    provenance_path = target.with_name(target.name + ".provenance.json")
    if target.exists():
        raise FileExistsError(f"Existing vector file will not be overwritten: {target}")
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    decoder = zlib.decompressobj(-15) if member.compress_type == zipfile.ZIP_DEFLATED else None
    full_hash = hashlib.sha256()
    compressed_hash = hashlib.sha256()
    received = written = checksum = newline_count = 0
    last_byte = b""
    next_progress = 100_000_000
    started = time.monotonic()
    print(f"Downloading {member.filename}: {member.compress_size:,} compressed bytes -> {member.file_size:,} source bytes", flush=True)
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as handle:
        if response.status != 206:
            raise ValueError("Source server did not honor member range request")
        while True:
            block = response.read(4 * 1024 * 1024)
            if not block:
                break
            received += len(block)
            compressed_hash.update(block)
            decoded = decoder.decompress(block) if decoder is not None else block
            handle.write(decoded)
            full_hash.update(decoded)
            written += len(decoded)
            checksum = zlib.crc32(decoded, checksum)
            newline_count += decoded.count(b"\n")
            if decoded:
                last_byte = decoded[-1:]
            if received >= next_progress:
                elapsed = time.monotonic() - started
                print(f"{received / member.compress_size:.1%}: {received:,} compressed bytes; {written:,} extracted; {elapsed:.1f}s", flush=True)
                next_progress += 100_000_000
        if decoder is not None:
            tail = decoder.flush()
            handle.write(tail)
            full_hash.update(tail)
            written += len(tail)
            checksum = zlib.crc32(tail, checksum)
            newline_count += tail.count(b"\n")
            if tail:
                last_byte = tail[-1:]
            if not decoder.eof:
                raise ValueError("Incomplete DEFLATE stream")
    if received != member.compress_size or written != member.file_size or checksum != member.CRC:
        raise ValueError(f"Source integrity mismatch: received={received}, written={written}, crc={checksum}")
    temporary.replace(target)
    provenance = {
        "requested_archive_url": url, "resolved_archive_url": archive.resolved_url,
        "archive_total_bytes": archive.size, "archive_etag": archive.etag,
        "archive_last_modified": archive.last_modified, "member": member.filename,
        "member_compression": member.compress_type, "member_header_offset": member.header_offset,
        "member_compressed_byte_range": [start, end], "compressed_bytes": received,
        "uncompressed_bytes": written, "crc32": checksum,
        "compressed_member_sha256": compressed_hash.hexdigest(), "sha256": full_hash.hexdigest(),
        "source_line_count": newline_count + int(bool(written) and last_byte != b"\n"),
        "artifact_scope": "complete unfiltered source vector file",
        "download_method": "HTTP byte-range extraction of ZIP member; archive CRC32 and uncompressed size verified",
        "path": str(target.resolve()),
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def filter_task_vocabulary(source_path, output_dir, asset, dimension, train_csv):
    """Copy matching original lines using only the existing training vocabulary.

    Source SHA256/row count describe the complete vector file; filtered metadata
    describes the separate acceleration artifact used by the experiment runner.
    """
    from neural import build_vocab

    source_path = Path(source_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_csv = Path(train_csv).resolve()
    with train_csv.open(newline="", encoding="utf-8") as handle:
        training_texts = [row["text"] for row in csv.DictReader(handle)]
    vocabulary = build_vocab(training_texts, min_freq=2, max_vocab=20000)
    wanted = set(vocabulary) - {"<pad>", "<unk>"}
    vocab_hash = hashlib.sha256(json.dumps(vocabulary, sort_keys=True).encode()).hexdigest()
    train_hash = hashlib.sha256(train_csv.read_bytes()).hexdigest()
    filtered = output_dir / (source_path.stem + ".task-vocab.txt")
    temporary = filtered.with_name(filtered.name + ".partial")
    full_hash = hashlib.sha256()
    subset_hash = hashlib.sha256()
    rows = 0
    matched = set()
    with source_path.open("rb") as source, temporary.open("wb") as target:
        for line_number, line in enumerate(source, 1):
            full_hash.update(line)
            fields = line.split()
            if not fields:
                continue
            if len(fields) != dimension + 1:
                raise ValueError(f"{source_path}:{line_number}: expected {dimension} vector columns, got {len(fields) - 1}")
            rows += 1
            token = fields[0].decode("utf-8")
            if token in wanted:
                if token in matched:
                    raise ValueError(f"Duplicate matching vector token: {token!r}")
                if not all(math.isfinite(float(value)) for value in fields[1:]):
                    raise ValueError(f"Nonfinite matching source vector: {token!r}")
                matched.add(token)
                target.write(line)
                subset_hash.update(line)
    provenance_file = source_path.with_name(source_path.name + ".provenance.json")
    if not provenance_file.is_file() and source_path.name == "glove.6B.100d.txt":
        provenance_file = source_path.with_name("provenance.json")
    provenance = json.loads(provenance_file.read_text())
    if provenance["sha256"] != full_hash.hexdigest():
        raise ValueError("Complete source file SHA256 does not match the download provenance")
    temporary.replace(filtered)
    pretrained_tokens = {"old100": 6_000_000_000, "old300": 6_000_000_000,
                         "dolma300": 220_000_000_000}[asset]
    metadata = {
        "source_url": provenance.get("requested_archive_url", provenance.get("source_url")),
        "source_file": str(source_path), "source_sha256": full_hash.hexdigest(),
        "source_rows": rows, "dimension": dimension, "pretraining_tokens": pretrained_tokens,
        "pretraining_tokens_precision": "rounded corpus size published by Stanford",
        "source_vocabulary_size": rows, "filtered_path": str(filtered),
        "filtered_sha256": subset_hash.hexdigest(), "filtered_rows": len(matched),
        "train_sha256": train_hash, "vocab_sha256": vocab_hash,
        "task_lexical_types": len(wanted), "matched_lexical_type_fraction": len(matched) / len(wanted),
        "filter_definition": "build_vocab(train.text,min_freq=2,max_vocab=20000); exclude PAD/UNK; copy source bytes without rewriting floats",
        "filter_uses_validation_or_test": False,
        "provenance_json": str(provenance_file),
    }
    subset_provenance = filtered.with_name(filtered.name + ".provenance.json")
    subset_provenance.write_text(json.dumps(metadata, indent=2) + "\n")
    registry_path = output_dir / "source_assets.json"
    registry = json.loads(registry_path.read_text()) if registry_path.is_file() else {}
    registry[asset] = metadata
    registry_temporary = registry_path.with_name(registry_path.name + ".partial")
    registry_temporary.write_text(json.dumps(registry, indent=2) + "\n")
    registry_temporary.replace(registry_path)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-url")
    parser.add_argument("--member", help="Omit to list available source members")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/pretrained")
    parser.add_argument("--filter-source", type=Path, help="Filter an already verified complete source file instead of downloading")
    parser.add_argument("--asset", choices=("old100", "old300", "dolma300"))
    parser.add_argument("--dimension", type=int)
    parser.add_argument("--train-csv", type=Path, default=Path(__file__).resolve().parents[1] / "data/train.csv")
    args = parser.parse_args()
    if args.filter_source:
        if args.archive_url or not args.asset or not args.dimension:
            parser.error("--filter-source requires --asset and --dimension, without --archive-url")
        result = filter_task_vocabulary(args.filter_source, args.output_dir, args.asset, args.dimension, args.train_csv)
    else:
        if not args.archive_url:
            parser.error("--archive-url is required for downloading")
        result = download_member(args.archive_url, args.member, args.output_dir)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
