"""Convert local WikiText-103, document rows or Dolly JSONL to document-level JSONL."""
import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from non_top_1_privacy_transfer.reporting.summary import digest,dump
from non_top_1_privacy_transfer.data.contamination import public_documents


def articles(lines):
    """Only a single level-one heading starts a new document in this convention."""
    part = []
    for line in lines:
        if not isinstance(line,str):
            raise ValueError("WikiText text must be a string")
        if re.fullmatch(r"= [^=].* =",line.strip()) and not line.strip().endswith("= ="):
            if part and "".join(part).strip():
                yield "".join(part).strip()
            part=[]
        part.append(line if line.endswith("\n") else line+"\n")
    if part and "".join(part).strip():
        yield "".join(part).strip()


def wiki_lines(paths):
    for path in paths:
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2048):
                if batch.num_columns != 1:
                    raise ValueError(f"Missing text column: {path}")
                yield from batch.column(0).to_pylist()
        else:
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if path.suffix.lower() == ".jsonl":
                        if line.strip():
                            yield json.loads(line)["text"]
                    else:
                        yield line.rstrip("\r\n")


def dolly(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    row=json.loads(line)
                    yield "\n".join(row[key].strip() for key in ("instruction","context","response")
                                    if row.get(key,"").strip())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format",choices=["wiki","dolly","documents"],required=True)
    p.add_argument("--input",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int,help="Keep the first N nonempty unique documents")
    a=p.parse_args(argv)
    snapshot=a.output.with_suffix(".snapshot.json")
    if a.output.suffix!=".jsonl" or a.output.exists() or snapshot.exists() or (a.limit is not None and a.limit<1):
        p.error("Use new .jsonl and snapshot paths, and a positive limit")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.format == "dolly":
        docs = dolly(a.input)
    else:
        docs = wiki_lines(a.input)
        if a.format == "wiki":
            docs = articles(docs)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        tmp=Path(tmp)
        raw=tmp/"raw.jsonl"
        def line(text):
            return json.dumps({"text":text},ensure_ascii=False)+"\n"
        with raw.open("w",encoding="utf-8") as out:
            for doc in docs:
                out.write(line(doc))
        n=0
        with (tmp/"final").open("w",encoding="utf-8") as out:
            for doc in public_documents(raw):
                out.write(line(doc))
                n+=1
                if n==a.limit:
                    break
        if not n:
            p.error("No usable documents")
        dump(tmp/"meta",dict(format=a.format,files=[dict(name=f.name,sha256=digest(f)) for f in a.input],
             documents=n,limit=a.limit,output_sha256=digest(tmp/"final")))
        (tmp/"final").rename(a.output)
        (tmp/"meta").rename(snapshot)
    print(n,"documents",a.output)


if __name__=="__main__":
    main()
