# split_corpus.py
# Split multiple raw text files into semantic chunks based on their content structure.
# Usage: python split_corpus.py
#
# In the Databricks pipeline (main.ipynb Step 1) only the splitter functions
# below are imported — the main()/RAW_DIR/OUT_DIR block is for optional local
# use on a laptop with a data/raw folder.

from pathlib import Path
import re
import sys

# -------------------- Configuration --------------------
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/chunks")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Minimum and maximum chunk sizes (characters) for sanity checks.
MIN_CHARS = 200
MAX_CHARS = 3000

# -------------------- Splitters --------------------

def split_fatf(text: str) -> list[str]:
    """
    Split FATF reports by 'Recommendation N' headings.
    If a Recommendation chunk is very long, further split by 'Criterion N.M'.
    """
    # Split on Recommendation headings (keep the heading in the chunk).
    parts = re.split(r'(?=Recommendation \d+)', text)
    chunks = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # If a part is too long and has Criterion subheadings, split again.
        if len(part) > MAX_CHARS and re.search(r'Criterion \d+\.\d+', part):
            sub_parts = re.split(r'(?=Criterion \d+\.\d+)', part)
            for sub in sub_parts:
                sub = sub.strip()
                if sub:
                    chunks.append(sub)
        else:
            chunks.append(part)
    return chunks


def split_numbered(text: str) -> list[str]:
    """
    Split documents that use a numbered list (1., 2., 3., ...).
    Keeps the introductory text before item 1 as its own chunk.
    """
    # Find the first line that starts with '1.'
    m = re.search(r'(?m)^1\.', text)
    if not m:
        # No numbered list found; return the whole text as one chunk.
        return [text.strip()] if text.strip() else []

    intro = text[:m.start()].strip()
    body = text[m.start():]

    # Split on lines starting with a number followed by a dot.
    parts = re.split(r'(?m)(?=^\d+\.)', body)
    chunks = []
    if intro:
        chunks.append(intro)
    for part in parts:
        part = part.strip()
        if part:
            chunks.append(part)
    return chunks


def split_markdown_headers(text: str) -> list[str]:
    """
    Split markdown documents on level-2 or level-3 headers (## or ###).
    """
    parts = re.split(r'(?m)(?=^#{2,3}\s)', text)
    return [p.strip() for p in parts if p.strip()]


def split_by_blank_lines(text: str, target_size: int = 800) -> list[str]:
    """
    Fallback splitter: merge paragraphs separated by blank lines until
    the chunk reaches roughly `target_size` characters.
    """
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) + 2 <= target_size:
            current = (current + "\n\n" + para).strip() if current else para
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks


# -------------------- File-to-Splitter Mapping --------------------

def choose_splitter(file_path: Path) -> callable:
    """
    Choose a splitter based on the file's folder name or its content.
    Adjust this logic to match your actual folder structure.
    """
    folder = file_path.parent.name.lower()

    if folder == "fatf":
        return split_fatf
    if folder == "ojk":
        return split_numbered
    if folder == "markdown":
        return split_markdown_headers

    # Fallback: inspect the first few lines of the file.
    try:
        head = "\n".join(file_path.read_text(encoding="utf-8").splitlines()[:20])
    except Exception:
        head = ""

    if re.search(r'Recommendation \d+', head):
        return split_fatf
    if re.search(r'(?m)^1\.', head):
        return split_numbered
    if re.search(r'(?m)^#{2,3}\s', head):
        return split_markdown_headers

    # Last resort: paragraph-based splitting.
    return split_by_blank_lines


# -------------------- Main Driver --------------------

def process_file(file_path: Path) -> list[str]:
    """Read a file, split it, and return the chunks."""
    text = file_path.read_text(encoding="utf-8")
    splitter = choose_splitter(file_path)
    chunks = splitter(text)

    # Drop chunks that are too short to be useful.
    chunks = [c for c in chunks if len(c) >= MIN_CHARS]

    # Warn about very long chunks.
    for i, chunk in enumerate(chunks):
        if len(chunk) > MAX_CHARS:
            print(f"  [warn] {file_path.name} chunk {i} is {len(chunk)} chars (>{MAX_CHARS})")

    return chunks


def main():
    # Recursively find all .txt and .md files under RAW_DIR.
    files = list(RAW_DIR.rglob("*.txt")) + list(RAW_DIR.rglob("*.md"))
    if not files:
        print(f"No .txt or .md files found under {RAW_DIR}")
        sys.exit(1)

    total_chunks = 0
    for file_path in sorted(files):
        rel = file_path.relative_to(RAW_DIR)
        chunks = process_file(file_path)

        # Save chunks to OUT_DIR, preserving the relative subfolder structure.
        out_subdir = OUT_DIR / rel.parent
        out_subdir.mkdir(parents=True, exist_ok=True)

        stem = file_path.stem
        for i, chunk in enumerate(chunks):
            out_file = out_subdir / f"{stem}__{i:02d}.txt"
            out_file.write_text(chunk, encoding="utf-8")

        total_chunks += len(chunks)
        print(f"{rel}: {len(chunks)} chunks")

    print(f"\nDone. {len(files)} files -> {total_chunks} chunks in {OUT_DIR}")


if __name__ == "__main__":
    main()