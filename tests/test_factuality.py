import json

import pytest
from test_qa import _two_event_record

from videocap.adapters import ResponseParseError
from videocap.aggregate import aggregate_qa_reports
from videocap.api import run_eval
from videocap.cli import main
from videocap.eval import evaluate_dataset
from videocap.factuality import (
    factuality_document,
    load_factuality,
    parse_factuality_batch,
    review_factuality,
    split_claims,
)
from videocap.qa import build_qa_record
from videocap.qa_runner import run_qa


class _Chat:
    def __init__(self, verdicts, *, model="fact-checker"):
        self.verdicts = list(verdicts)
        self.model = model
        self.max_tokens = 1200
        self.prompts = []

    def complete_parsed(self, messages, *, max_tokens, parse):
        self.prompts.append(messages[0]["content"])
        return parse(self.verdicts.pop(0))


class _LLM:
    def __init__(self, chat):
        self.chat = chat


def _batch(examples, verdict="supported"):
    return json.dumps(
        [
            {"qa_id": example["qa_id"], "verdict": verdict, "reason": "against cited evidence"}
            for example in examples
        ]
    )


def test_split_claims_splits_sentences_without_losing_order():
    assert split_claims("A rabbit appears. It hops! Is it fast?") == [
        "A rabbit appears.",
        "It hops!",
        "Is it fast?",
    ]
    assert split_claims("Rabbit runs.然后停下。") == ["Rabbit runs.", "然后停下。"]
    assert split_claims("   ") == []


def test_factuality_batch_requires_complete_unique_verdicts():
    good = json.dumps(
        [
            {"qa_id": "a", "verdict": "supported", "reason": "yes"},
            {"qa_id": "b", "verdict": "contradicted", "reason": "no"},
        ]
    )
    assert parse_factuality_batch(good, ["a", "b"])["b"]["verdict"] == "contradicted"
    with pytest.raises(ResponseParseError, match="omitted"):
        parse_factuality_batch(good, ["a", "b", "c"])
    with pytest.raises(ResponseParseError, match="repeated"):
        parse_factuality_batch(
            json.dumps([{"qa_id": "a", "verdict": "supported", "reason": "x"}] * 2),
            ["a"],
        )
    with pytest.raises(ResponseParseError, match="one of"):
        parse_factuality_batch(
            json.dumps([{"qa_id": "a", "verdict": "true", "reason": "x"}]), ["a"]
        )
    with pytest.raises(ResponseParseError, match="reason"):
        parse_factuality_batch(
            json.dumps([{"qa_id": "a", "verdict": "supported", "reason": ""}]), ["a"]
        )


def test_review_factuality_cites_only_referenced_events_and_records_evidence_hash():
    record = _two_event_record()
    examples = build_qa_record(record)["examples"]
    example = next(e for e in examples if e["provenance"]["event_ids"] == ["event_0001"])
    chat = _Chat([_batch([example], "unverifiable")])
    result = review_factuality([example], record, _LLM(chat))
    verdict = result[example["qa_id"]]
    evidence = chat.prompts[0].split("<EVIDENCE>", 1)[1].split("</EVIDENCE>", 1)[0]
    assert "walks into a meadow" in evidence and "wakes up" not in evidence
    assert verdict["verdict"] == "unverifiable"
    assert verdict["evidence_event_ids"] == ["event_0001"]
    assert verdict["evidence"] == [record["events"][1]["caption"]]
    assert verdict["claims"]
    assert len(verdict["evidence_sha256"]) == 64
    assert "verdict" not in example


def test_qa_runner_writes_factuality_jsonl_without_filtering_examples_and_marks_verdicts(tmp_path):
    record = _two_event_record()
    examples = build_qa_record(record)["examples"]
    reply = json.dumps(
        [
            {
                "qa_id": e["qa_id"],
                "verdict": "supported" if i % 2 == 0 else "contradicted",
                "reason": "checked",
            }
            for i, e in enumerate(examples)
        ]
    )
    fact_llm = _LLM(_Chat([reply]))
    result = run_qa(
        [record],
        output=tmp_path / "qa.jsonl",
        report=tmp_path / "report.json",
        output_root=tmp_path / "runs",
        run_id="facts",
        generated_questions=1,
        factuality_llm=fact_llm,
    )
    assert result.summary["succeeded"] == 1
    qa_doc = json.loads((tmp_path / "qa.jsonl").read_text(encoding="utf-8"))
    assert len(qa_doc["examples"]) == len(examples)
    evidence = json.loads((result.run_dir / "factuality.jsonl").read_text(encoding="utf-8"))
    assert evidence["schema_version"] == "videocap-factuality/v0.1"
    assert len(evidence["verdicts"]) == len(examples)
    assert {v["verdict"] for v in evidence["verdicts"].values()} == {"supported", "contradicted"}
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["videos"][0]["factuality"]
    assert report["factuality_summary"]["answers"] == len(examples)
    loaded = load_factuality(tmp_path / "qa.jsonl.factuality.jsonl")
    assert loaded[record["video_id"]][examples[0]["qa_id"]]["verdict"] == "supported"


def test_eval_factuality_metrics_are_opt_in_and_can_drive_thresholds():
    from test_eval import _record

    from videocap.eval import DEFAULT_THRESHOLDS

    before = _record("demo", caption="A rabbit hops.")
    reference = _record("demo", caption="A rabbit hops.")
    verdicts = {
        "a": {"verdict": "supported"},
        "b": {"verdict": "contradicted"},
        "c": {"verdict": "unverifiable"},
        "d": {"verdict": "supported"},
    }
    legacy = evaluate_dataset([before], [reference])
    assert "factuality_f1" not in legacy["aggregate"]
    report = evaluate_dataset(
        [before],
        [reference],
        factuality={"demo": verdicts},
        thresholds={"factuality_f1": 0.5, "contradiction_rate": 0.25, "global_caption_f1": 1.0},
    )
    metrics = report["records"][0]["metrics"]
    assert metrics["factuality_f1"] == pytest.approx(0.5)
    assert metrics["contradiction_rate"] == pytest.approx(0.25)
    assert report["records"][0]["accepted"] is True
    from videocap.eval import ReferenceSet

    high = run_eval([before], [ReferenceSet("ref", (reference,))], factuality={"demo": verdicts})
    assert high["records"][0]["metrics"]["factuality_f1"] == pytest.approx(0.5)
    assert report["factuality_summary"]["answers"] == 4
    assert DEFAULT_THRESHOLDS["global_caption_f1"] == 0.5


def test_load_factuality_and_cli_eval_with_factuality_file(tmp_path, capsys):
    from test_eval import _record

    record = _record("demo", caption="A rabbit hops.")
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text("")
    facts = tmp_path / "facts.jsonl"
    facts.write_text(
        json.dumps(
            factuality_document(record, {"q1": {"verdict": "contradicted", "reason": "nope"}})
        )
        + "\n",
        encoding="utf-8",
    )
    annotations = tmp_path / "annotations.jsonl"
    annotations.write_text(json.dumps(record) + "\n")
    refs = tmp_path / "refs.jsonl"
    refs.write_text(json.dumps(record) + "\n")
    out = tmp_path / "eval.json"
    assert (
        main(
            ["eval", str(annotations), str(refs), "--output", str(out), "--factuality", str(facts)]
        )
        == 0
    )
    summary = json.loads(out.read_text())
    assert summary["records"][0]["metrics"]["contradiction_rate"] == 1.0
    assert load_factuality(facts)["demo"]["q1"]["verdict"] == "contradicted"
    with pytest.raises(ValueError):
        load_factuality(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["eval", "--help"])
    assert exc.value.code == 0
    assert "--factuality" in capsys.readouterr().out


def test_aggregate_qa_reports_counts_factuality_verdicts(tmp_path):
    record = _two_event_record()
    report = {
        "schema_version": "videocap-qa-report/v0.1",
        "videos": [
            {
                "video_id": "demo",
                "examples": 2,
                "rejected_total": 0,
                "answer_grounding_f1": {},
                "factuality": {
                    "q1": {"verdict": "supported", "model": "m", "claims": ["a."]},
                    "q2": {"verdict": "contradicted", "model": "m", "claims": ["a.", "b."]},
                },
            }
        ],
    }
    run = tmp_path / "run-a"
    run.mkdir()
    (run / "annotations.jsonl").write_text(json.dumps(record) + "\n")
    (run / "qa-report.json").write_text(json.dumps(report))
    summary = aggregate_qa_reports([run])
    assert summary["factuality"]["supported"] == 1
    assert summary["factuality"]["contradicted"] == 1
    assert summary["factuality"]["claims"] == 3
    assert summary["factuality"]["by_model"]["m"]["supported"] == 1
