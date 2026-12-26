r"""Rewrite train chunks into negativ / neutral / positiv tone, keeping the stance.

Each chunk gets all three tone versions in one request. The version matching
the original tone is a same-tone paraphrase (control condition); the others
are tone flips. Only the train split is used, so dev/test never leak.

Runs through the Message Batches API (50% cost, usually done within an hour).
If the script is interrupted, rerun with --batch-id to collect the results.

Pilot (4 chunks per stance x tone cell, ~48 chunks):
.\.venv-labelstudio\Scripts\python.exe .\src\augmentation\01_rewrite_tone.py --per-cell 4

Full train split:
.\.venv-labelstudio\Scripts\python.exe .\src\augmentation\01_rewrite_tone.py --output .\data\augmentation\rewrites_full.csv
"""

import argparse
import json
import time
from pathlib import Path

import anthropic
import pandas as pd
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "nli" / "nli_train.csv"
OUT_DIR = ROOT / "data" / "augmentation"
MODEL = "claude-opus-5-5"
TONES = ("negativ", "neutral", "positiv")
SEED = 20261105
HYPOTHESIS = "Migration nach Deutschland soll reduziert oder restriktiver gehandhabt werden."

SYSTEM = """Schreibe einen Bundestagsreden-Ausschnitt dreimal um: negativ, neutral, positiv.

Strikte Regeln:
- Haltung zur angegebenen Hypothese und Stance exakt beibehalten.
- Keine Fakten, Zahlen, Namen, Zitate, Maßnahmen oder Meinungen ändern oder hinzufügen.
- Nur Wortwahl, Bewertung und Rhetorik ändern; ungefähre Länge und Struktur beibehalten.
- natürliches Deutsch; keine Einleitung oder Erklärung.
- negativ = abwertend/empört; neutral = sachlich; positiv = anerkennend/zuversichtlich.

Gib nur JSON aus: {"negativ":"…","neutral":"…","positiv":"…"}."""

SCHEMA = {
    "type": "object",
    "properties": {tone: {"type": "string"} for tone in TONES},
    "required": list(TONES),
    "additionalProperties": False,
}


def sample(train, per_cell):
    """All train chunks, or a pilot with per_cell chunks per stance x tone cell."""
    if not per_cell:
        return train
    return train.groupby(["stance_3", "tone"]).sample(n=per_cell, random_state=SEED)


def submit(client, chunks):
    requests = [
        Request(
            custom_id=row.candidate_id,
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=8000,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{
                    "role": "user",
                    "content": (
                        f"Hypothese:\n{HYPOTHESIS}\n\n"
                        f"Stance: {row.stance_3}\n"
                        f"Originalton: {row.tone}\n\n"
                        f"Originaltext:\n{row.premise}"
                    ),
                }],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            ),
        )
        for row in chunks.itertuples()
    ]
    return client.messages.batches.create(requests=requests).id


def wait(client, batch_id):
    while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        print(f"{time.strftime('%H:%M')} processing: {batch.request_counts.processing}")
        time.sleep(60)
    print(f"Done. succeeded: {batch.request_counts.succeeded}, errored: {batch.request_counts.errored}")


def collect(client, batch_id):
    rewrites, failed = {}, {}
    for result in client.messages.batches.results(batch_id):
        message = result.result.message if result.result.type == "succeeded" else None
        if message is None or message.stop_reason != "end_turn":
            failed[result.custom_id] = message.stop_reason if message else result.result.type
            continue
        text_blocks = [block.text for block in message.content if block.type == "text"]
        if len(text_blocks) != 1:
            failed[result.custom_id] = "unexpected_content_blocks"
            continue
        try:
            parsed = json.loads(text_blocks[0])
        except json.JSONDecodeError:
            failed[result.custom_id] = "invalid_json"
            continue
        if (
            not isinstance(parsed, dict)
            or set(parsed) != set(TONES)
            or any(not isinstance(parsed[tone], str) or not parsed[tone].strip() for tone in TONES)
        ):
            failed[result.custom_id] = "invalid_schema_or_empty_text"
            continue
        rewrites[result.custom_id] = parsed
    return rewrites, failed


def main():
    parser = argparse.ArgumentParser(description="Rewrite train chunks into three tones.")
    parser.add_argument("--per-cell", type=int, help="Pilot: chunks per stance x tone cell (default: all).")
    parser.add_argument("--batch-id", help="Collect an already submitted batch instead of submitting.")
    parser.add_argument("--output", type=Path, default=OUT_DIR / "rewrites_pilot.csv")
    args = parser.parse_args()

    client = anthropic.Anthropic()
    train = pd.read_csv(TRAIN)
    # The batch id is saved next to the output, so a rerun collects instead of paying again.
    id_file = args.output.with_suffix(".batch_id")
    batch_id = args.batch_id or (id_file.read_text().strip() if id_file.exists() else None)
    if not batch_id:
        chunks = sample(train, args.per_cell)
        batch_id = submit(client, chunks)
        id_file.parent.mkdir(parents=True, exist_ok=True)
        id_file.write_text(batch_id)
        print(f"Submitted {len(chunks)} chunks as batch {batch_id} (rerun with --batch-id {batch_id} if interrupted)")
    wait(client, batch_id)
    rewrites, failed = collect(client, batch_id)

    original = train.set_index("candidate_id").loc[list(rewrites)]
    rows = [
        {
            "candidate_id": cid,
            "stance_3": original.at[cid, "stance_3"],
            "nli_label": original.at[cid, "nli_label"],
            "original_tone": original.at[cid, "tone"],
            "target_tone": tone,
            "is_paraphrase": tone == original.at[cid, "tone"],
            "original_premise": original.at[cid, "premise"],
            "premise": versions[tone],
            "hypothesis": original.at[cid, "hypothesis"],
        }
        for cid, versions in rewrites.items()
        for tone in TONES
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} rewrites for {len(rewrites)} chunks to {args.output}")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()
