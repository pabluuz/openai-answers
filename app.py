from pathlib import Path

from ask import CsvRagAnswerer
from grade import CsvAnswerGrader


def main(input_csv: str) -> int:
    in_path = Path(input_csv)
    if not in_path.exists():
        print(f"File not found: {in_path}")
        return 2

    answerer = CsvRagAnswerer()
    answers_path = answerer.run(str(in_path))
    print(f"Answers saved: {answers_path}")

    grader = CsvAnswerGrader(model="gpt-4.1-mini")
    graded_path = grader.run(str(answers_path))
    print(f"Graded saved: {graded_path}")

    return 0


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python main.py input.csv")

    raise SystemExit(main(sys.argv[1]))
