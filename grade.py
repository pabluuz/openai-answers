import os
import csv
import time
import json
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


class CsvAnswerGrader:
    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        retries: int = 4,
        retry_backoff_base: float = 1.5,
        default_delimiter: str = ";",
        encoding: str = "utf-8",
    ):
        self.model = model
        self.retries = retries
        self.retry_backoff_base = retry_backoff_base
        self.default_delimiter = default_delimiter
        self.encoding = encoding

        load_dotenv()
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("Missing OPENAI_API_KEY in .env")

        self.client = OpenAI()

    def run(self, input_csv: str) -> Path:
        in_path = Path(input_csv)
        if not in_path.exists():
            raise SystemExit(f"File not found: {in_path}")

        out_path = in_path.with_suffix(f".graded{in_path.suffix}")
        delim = self._sniff_delimiter(in_path)

        # nmb of rows for tqdm will be required to show progress bar
        with in_path.open("r", newline="", encoding=self.encoding) as fin:
            total_rows = sum(1 for _ in csv.reader(fin, delimiter=delim))

        total_score = 0
        graded_count = 0

        with in_path.open("r", newline="", encoding=self.encoding) as fin, out_path.open(
            "w", newline="", encoding=self.encoding
        ) as fout:
            reader = csv.reader(fin, delimiter=delim)
            writer = csv.writer(
                fout,
                delimiter=delim,
                quotechar='"',
                quoting=csv.QUOTE_MINIMAL,
                lineterminator="\n",
            )

            for row in tqdm(reader, total=total_rows, desc="Grading"):
                processed = self._process_row(row)
                # row[3] is score, it might be non-integer if grading failed, so we try-except
                try:
                    score = int(processed[3])
                    total_score += score
                    graded_count += 1
                except Exception:
                    print(f"\nNie można przetworzyć wyniku oceny: {processed[3]!r}")
                    print(f"\nPytanie: {row[0]!r}, Gold: {row[1]!r}, Agent: {row[2]!r}")
                    print("\nWynik będzie błędny. Kontynuowanie...\n")
                writer.writerow(processed)

        if graded_count > 0:
            avg = total_score / graded_count
            print(f"\nŚrednia punktacja AI: {avg:.2f} (na podstawie {graded_count} odpowiedzi)")
        else:
            print("\nBrak ocenionych odpowiedzi do obliczenia średniej.")

        return out_path

    def _process_row(self, row: list[str]) -> list[str]:
        if not row:
            return row

        while len(row) < 5:
            row.append("")

        question = (row[0] or "").strip()
        gold = (row[1] or "").strip()
        agent = (row[2] or "").strip()

        if not question or not gold:
            row[3] = row[3] or ""
            row[4] = row[4] or ""
            return row

        if not agent:
            row[3] = "0"
            row[4] = "Agent answer is empty."
            return row

        score, reason = self._grade_with_retry(question, gold, agent)
        row[3] = str(score)
        row[4] = reason
        return row

    def _grade_with_retry(self, question: str, gold: str, agent: str) -> tuple[int, str]:
        last_err = None
        for attempt in range(self.retries):
            try:
                return self._grade(question, gold, agent)
            except Exception as e:
                last_err = e
                time.sleep(self.retry_backoff_base * (attempt + 1))
        return 0, f"[ERROR] {type(last_err).__name__}: {last_err}"

    def _grade(self, question: str, gold: str, agent: str) -> tuple[int, str]:
        system = (
            "You are a strict grader. You must compare the agent answer against the gold (correct) answer.\n"
            "Return ONLY valid JSON.\n"
            "Critical rule: if the agent answer contains a gross/critical mistake relative to the gold answer, "
            "the score MUST be 0 with no exceptions.\n"
            "Score is an integer from 0 to 100.\n"
            "Justification must be concise, factual and in polish language."
        )

        user = (
            "Grade the agent answer against the gold answer.\n\n"
            f"QUESTION:\n{question}\n\n"
            f"GOLD ANSWER:\n{gold}\n\n"
            f"AGENT ANSWER:\n{agent}\n\n"
            "Output JSON with exactly these keys:\n"
            '{ "score": <int 0-100>, "justification": "<string>" }\n'
            "No extra keys. No markdown."
        )

        resp = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )

        text = (getattr(resp, "output_text", "") or "").strip()
        data = self._parse_json_object(text)

        score = int(data.get("score", 0))
        score = max(0, min(100, score))

        justification = str(data.get("justification", "")).strip()
        if not justification:
            justification = "No justification provided."

        return score, justification

    def _parse_json_object(self, text: str) -> dict:
        try:
            return json.loads(text)
        except Exception:
            pass

        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ValueError(f"Model did not return JSON. Got: {text[:200]!r}")

        return json.loads(m.group(0))

    def _sniff_delimiter(self, path: Path) -> str:
        sample = path.read_text(encoding=self.encoding, errors="ignore")[:4096]
        try:
            return csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"]).delimiter
        except csv.Error:
            return self.default_delimiter


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python grade_csv.py input.csv")

    grader = CsvAnswerGrader()
    out = grader.run(sys.argv[1])
    print(f"Saved: {out}")
