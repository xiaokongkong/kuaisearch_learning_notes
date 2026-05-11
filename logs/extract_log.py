import re
from pathlib import Path

LOGS_DIR = Path(__file__).parent

# (input filename, total steps in the tqdm denominator)
FILES = [
    # ("recall_gr.txt", 213630),
    ("recall_doc2query.txt", 20526),
]


def make_pattern(total: int) -> re.Pattern:
    # Match tqdm progress lines where the numerator's last two digits are 02..98
    # (i.e. drop the middle of every hundred, keep ...00, ...01, ...99).
    return re.compile(rf"\d+(0[2-9]|[1-8]\d|9[0-8])/{total}\b")


def filter_file(path: Path, total: int) -> None:
    pattern = make_pattern(total)
    out_path = path.with_suffix(path.suffix + ".filtered")

    kept = 0
    dropped = 0
    in_run = False  # True while we're inside a consecutive dropped block

    with path.open("r", encoding="utf-8", errors="replace") as fin, \
         out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if pattern.search(line):
                if not in_run:
                    fout.write("...\n")
                    in_run = True
                dropped += 1
            else:
                in_run = False
                fout.write(line)
                kept += 1

    print(f"{path.name}: kept={kept} dropped={dropped} -> {out_path.name}")


def main():
    for name, total in FILES:
        path = LOGS_DIR / name
        if not path.exists():
            print(f"[skip] {name} not found")
            continue
        filter_file(path, total)


if __name__ == "__main__":
    main()
