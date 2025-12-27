import os
import csv
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm


class CsvRagAnswerer:
    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        max_num_results: int = 6,
        retries: int = 4,
        retry_backoff_base: float = 1.5,
        default_delimiter: str = ";",
        encoding: str = "utf-8",
    ):
        load_dotenv()
        vector_store_id = os.getenv("VECTOR_STORE_ID")
        if not vector_store_id:
            raise SystemExit("Missing VECTOR_STORE_ID in .env")
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("Missing OPENAI_API_KEY in .env")

        self.vector_store_id = vector_store_id
        self.model = model
        self.max_num_results = max_num_results
        self.retries = retries
        self.retry_backoff_base = retry_backoff_base
        self.default_delimiter = default_delimiter
        self.encoding = encoding
        self.client = OpenAI()

    def run(self, input_csv: str) -> Path:
        in_path = Path(input_csv)
        if not in_path.exists():
            raise SystemExit(f"File not found: {in_path}")

        out_path = in_path.with_suffix(f".answers{in_path.suffix}")
        delim = self._sniff_delimiter(in_path)

        # nmb of rows for tqdm will be required to show progress bar
        with in_path.open("r", newline="", encoding=self.encoding) as fin:
            total_rows = sum(1 for _ in csv.reader(fin, delimiter=delim))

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

            for row in tqdm(reader, total=total_rows, desc="Processing"):
                writer.writerow(self._process_row(row))

        return out_path

    def _process_row(self, row: list[str]) -> list[str]:
        if not row:
            return row

        while len(row) < 3:
            row.append("")

        question = (row[0] or "").strip()
        if not question:
            return row

        row[2] = self._ask_with_retry(question)
        return row

    def _ask_with_retry(self, question: str) -> str:
        for attempt in range(self.retries):
            try:
                return self._ask(question)
            except Exception as e:
                if attempt == self.retries - 1:
                    return f"[ERROR] {type(e).__name__}: {e}"
                time.sleep(self.retry_backoff_base * (attempt + 1))
        return "[ERROR] Unknown"

    def _ask(self, question: str) -> str:
        resp = self.client.responses.create(
            model=self.model,
            input=question,
            tools=[{
                "type": "file_search",
                "vector_store_ids": [self.vector_store_id],
                "max_num_results": self.max_num_results,
            }],
        )
        return (getattr(resp, "output_text", "") or "").strip()

    def _sniff_delimiter(self, path: Path) -> str:
        sample = path.read_text(encoding=self.encoding, errors="ignore")[:4096]
        try:
            return csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"]).delimiter
        except csv.Error:
            return self.default_delimiter


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python app.py input.csv")

    answerer = CsvRagAnswerer()
    out = answerer.run(sys.argv[1])
    print(f"Saved: {out}")
