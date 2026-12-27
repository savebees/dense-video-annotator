import json
from collections import Counter

import pytest

from videocap.eval import _f1, _tokens, evaluate_dataset, evaluate_record


def _record(
    video_id: str = "demo",
    *,
    duration_ms: int = 10_000,
    events=None,
    caption: str = "A rabbit hops across the field.",
):
    if events is None:
        events = [
            {
                "event_id": "event_0000",
                "start_ms": 0,
                "end_ms": duration_ms,
                "evidence_frames_ms": [0, duration_ms - 1],
                "caption": caption,
            }
        ]
    return {
        "schema_version": "videocap/v0.2",
        "video_id": video_id,
        "duration_ms": duration_ms,
        "captions": {
            "short": "A rabbit hops.",
            "main_object": "The rabbit hops across a field.",
            "background": "A green field.",
            "camera": "A wide shot.",
            "detailed": caption,
        },
        "events": events,
    }


def _event(event_id, start_ms, end_ms, *, caption="A rabbit hops."):
    return {
        "event_id": event_id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "evidence_frames_ms": [start_ms, end_ms - 1],
        "caption": caption,
    }


def test_cjk_text_is_tokenized_per_character_without_splitting_latin_words():
    assert _tokens("兔子 rabbit，奔跑") == Counter(
        {"兔": 1, "子": 1, "rabbit": 1, "奔": 1, "跑": 1}
    )


def test_cjk_f1_does_not_collapse_whole_clauses():
    left = "大兔子在昏暗的洞穴中醒来，走进明亮的草地。"
    right = "大兔子在昏暗的洞穴中醒来，走进明亮的草地，望向天空。"

    assert _f1(left, right) > 0.7


def test_evaluate_record_accepts_an_identical_annotation():
    record = _record()

    report = evaluate_record(record, record)

    assert report["accepted"] is True
    assert report["metrics"]["global_caption_f1"] == 1.0
    assert report["metrics"]["event_boundary_iou"] == 1.0
    assert report["metrics"]["hallucination"] == 0.0


def test_evaluate_record_computes_exact_metrics_from_hand_calculated_fixture():
    reference = _record(
        duration_ms=400,
        caption="red green blue",
        events=[
            _event("event_0000", 0, 100, caption="alpha beta"),
            _event("event_0001", 200, 400, caption="gamma delta"),
        ],
    )
    candidate = _record(
        duration_ms=400,
        caption="Gamma delta alpha!",
        events=[
            _event("event_0000", 50, 150, caption="alpha gamma"),
            _event("event_0001", 250, 400, caption="delta"),
        ],
    )

    report = evaluate_record(candidate, reference)

    # Intervals: [50,150] vs [0,100] -> IoU=50/150, [250,400] vs [200,400] -> 150/200.
    assert report["metrics"]["event_boundary_iou"] == pytest.approx((50 / 150 + 150 / 200) / 2)
    # Caption F1: (alpha,gamma)/(alpha,beta) -> 2*1/4=0.5; (delta)/(gamma,delta) -> 2*1/3.
    assert report["metrics"]["event_caption_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    # Global caption F1: per-dimension averages including the shared detailed field.
    assert report["metrics"]["global_caption_f1"] < 1.0
    # Event intervals are half-open: candidate covers [50,150) and [250,400) = 250/400 of the
    # video; reference covers [0,100) and [200,400) = 300/400.
    assert report["metrics"]["temporal_coverage"] == pytest.approx(250 / 400)
    assert report["metrics"]["temporal_coverage_delta"] == pytest.approx(50 / 400)
    # detailed: gamma delta alpha; event text: alpha gamma delta -> every detailed token covered.
    assert report["metrics"]["consistency"] == pytest.approx(1.0)
    candidate_all_text = " ".join(
        (*candidate["captions"].values(), *(event["caption"] for event in candidate["events"]))
    )
    reference_all_text = " ".join(
        (*reference["captions"].values(), *(event["caption"] for event in reference["events"]))
    )
    assert report["metrics"]["hallucination"] == pytest.approx(
        1
        - sum((_tokens(candidate_all_text) & _tokens(reference_all_text)).values())
        / sum(_tokens(candidate_all_text).values())
    )
    assert report["matched_events"] == 2
    assert report["candidate_events"] == 2
    assert report["reference_events"] == 2
    assert report["accepted"] is True


def test_evaluate_record_flags_an_annotation_with_inconsistent_event_captions():
    reference = _record(duration_ms=400, caption="red green blue")
    candidate = _record(
        duration_ms=400,
        caption="red red green",
        events=[_event("event_0000", 0, 400, caption="alpha gamma delta")],
    )

    report = evaluate_record(candidate, reference)

    assert report["metrics"]["consistency"] == 0.0
    assert report["metrics"]["event_caption_f1"] == 0.0
    assert report["metrics"]["global_caption_f1"] == pytest.approx(14 / 15)
    assert report["accepted"] is False


def test_event_matching_is_one_to_one_and_prefers_higher_iou():
    reference = _record(
        duration_ms=1_000,
        events=[
            _event("event_0000", 0, 100),
            _event("event_0001", 100, 300),
        ],
    )
    candidate = _record(
        duration_ms=1_000,
        events=[
            _event("event_0000", 0, 160),
            _event("event_0001", 0, 100),
            _event("event_0002", 500, 700),
        ],
    )

    report = evaluate_record(candidate, reference)

    assert report["matched_events"] == 2
    assert report["candidate_events"] == 3
    assert report["reference_events"] == 2
    # Greedy matching by descending IoU: [0,100] vs [0,100] IoU=1.0 first, then
    # [0,160] pairs with [100,300] IoU=60/300=0.2; unmatched candidate scores 0.
    assert report["metrics"]["event_boundary_iou"] == pytest.approx((1.0 + 0.2) / 3)


def test_event_matching_skips_non_overlapping_events():
    reference = _record(duration_ms=1_000, events=[_event("event_0000", 0, 100)])
    candidate = _record(duration_ms=1_000, events=[_event("event_0000", 500, 700)])

    report = evaluate_record(candidate, reference)

    assert report["matched_events"] == 0
    assert report["metrics"]["event_boundary_iou"] == 0.0
    assert report["metrics"]["event_caption_f1"] == 0.0


def test_temporal_coverage_merges_overlapping_and_touching_events():
    candidate = _record(
        duration_ms=1_000,
        events=[
            _event("event_0000", 0, 200),
            _event("event_0001", 100, 400),
            _event("event_0002", 400, 600),
            _event("event_0003", 800, 900),
        ],
    )

    report = evaluate_record(candidate, candidate)

    assert report["metrics"]["temporal_coverage"] == pytest.approx(700 / 1_000)


def test_coverage_delta_penalizes_extra_coverage_beyond_the_reference():
    reference = _record(duration_ms=1_000, events=[_event("event_0000", 400, 600)])
    candidate = _record(duration_ms=1_000, events=[_event("event_0000", 0, 1_000)])

    report = evaluate_record(candidate, reference)

    assert report["metrics"]["temporal_coverage"] == 1.0
    assert report["metrics"]["temporal_coverage_delta"] == pytest.approx(0.8)
    assert report["accepted"] is False


def test_hallucination_is_one_minus_reference_supported_precision():
    reference = _record(
        duration_ms=1_000,
        caption="A rabbit hops.",
        events=[_event("event_0000", 0, 1_000, caption="It lands.")],
    )
    candidate = _record(
        duration_ms=1_000,
        caption="A rabbit hops a purple unicorn.",
        events=[_event("event_0000", 0, 1_000, caption="It lands on the moon.")],
    )

    report = evaluate_record(candidate, reference)

    # Candidate-only token occurrences in the whole annotation: purple, unicorn, the, moon.
    # Every reference token is a subset of candidate tokens, so the overlap is
    # sum(reference tokens), and precision = |overlap| / |candidate tokens|.
    candidate_all_text = " ".join(
        (*candidate["captions"].values(), candidate["events"][0]["caption"])
    )
    candidate_tokens = sum(_tokens(candidate_all_text).values())
    reference_all_text = " ".join(
        (*reference["captions"].values(), reference["events"][0]["caption"])
    )
    reference_tokens = sum(_tokens(reference_all_text).values())
    assert report["metrics"]["hallucination"] == pytest.approx(
        1 - reference_tokens / candidate_tokens
    )


def test_thresholds_are_inclusive_and_direction_aware():
    record = _record()
    slightly_off = _record(caption="A rabbit hops across the field a.")
    baseline = evaluate_record(slightly_off, record)
    hallucination = baseline["metrics"]["hallucination"]
    assert 0 < hallucination < 0.5
    assert baseline["accepted"] is True

    all_ones = {
        "global_caption_f1": 1.0,
        "event_boundary_iou": 1.0,
        "event_caption_f1": 1.0,
        "consistency": 1.0,
    }
    exact = dict(all_ones, temporal_coverage_delta=0.0, hallucination=0.0)
    assert evaluate_record(record, record, thresholds=exact)["accepted"] is True

    # A lower-bound threshold just above a metric rejects; exactly at it passes.
    assert (
        evaluate_record(record, record, thresholds=dict(exact, consistency=1.0001))["accepted"]
        is False
    )
    assert (
        evaluate_record(record, record, thresholds=dict(exact, consistency=1.0))["accepted"] is True
    )
    # An upper-bound metric passes when it equals the ceiling and fails when it exceeds it.
    near = dict(all_ones)
    for name in ("global_caption_f1", "event_caption_f1"):
        near[name] = baseline["metrics"][name]
    at_bound = dict(near, temporal_coverage_delta=0.0, hallucination=hallucination)
    assert evaluate_record(slightly_off, record, thresholds=at_bound)["accepted"] is True
    below_bound = dict(at_bound, hallucination=hallucination - 1e-6)
    assert evaluate_record(slightly_off, record, thresholds=below_bound)["accepted"] is False
    # An empty threshold mapping accepts every record.
    assert evaluate_record(slightly_off, record, thresholds={})["accepted"] is True


def test_evaluate_record_rejects_mismatched_identity_or_duration():
    record = _record()

    with pytest.raises(ValueError, match="video_id"):
        evaluate_record(record, _record("other"))
    with pytest.raises(ValueError, match="duration_ms"):
        evaluate_record(record, _record("demo", duration_ms=9_999, events=record["events"]))


def test_evaluate_dataset_aligns_by_video_id_and_computes_macro_aggregate():
    reference_a = _record("a")
    reference_b = _record("b", caption="A rabbit hops.")
    candidate_a = _record("a", caption="A fox.")
    candidate_b = _record("b", caption="A rabbit hops.")

    report = evaluate_dataset(
        [candidate_b, candidate_a],
        [reference_a, reference_b],
        split="test",
    )

    assert report["schema_version"] == "videocap-eval/v0.1"
    assert report["split"] == "test"
    assert report["videos"] == 2
    # Records are reported in video_id order, independent of input ordering.
    assert [record["video_id"] for record in report["records"]] == ["a", "b"]
    # Video "a" has unrelated captions and so fails the caption thresholds; "b" is an exact match.
    assert report["records"][0]["accepted"] is False
    assert report["records"][1]["accepted"] is True
    assert report["accepted"] == 1
    assert report["thresholds"] == {
        "global_caption_f1": 0.5,
        "event_boundary_iou": 0.5,
        "event_caption_f1": 0.5,
        "temporal_coverage_delta": 0.2,
        "consistency": 0.5,
        "hallucination": 0.5,
    }
    # Aggregate is the unweighted (macro) mean over per-video metric values.
    assert report["aggregate"]["global_caption_f1"] == pytest.approx(
        (
            report["records"][0]["metrics"]["global_caption_f1"]
            + report["records"][1]["metrics"]["global_caption_f1"]
        )
        / 2
    )
    assert report["aggregate"]["event_boundary_iou"] == pytest.approx(1.0)
    assert report["aggregate"]["hallucination"] > 0.0
    assert set(report["records"][0]["metrics"]) <= set(report["aggregate"])
    for dimension in ("short", "main_object", "background", "camera", "detailed"):
        assert report["aggregate"][f"caption_f1_by_dimension.{dimension}"] == pytest.approx(
            sum(row["caption_f1_by_dimension"][dimension] for row in report["records"]) / 2
        )


def test_evaluate_dataset_rejects_duplicate_ids_and_misaligned_sets():
    record = _record()
    with pytest.raises(ValueError, match="unique"):
        evaluate_dataset([record, record], [record])
    with pytest.raises(ValueError, match="sets must match"):
        evaluate_dataset([record], [_record("other")])


def test_cjk_bigram_tokenizer_scores_neighbouring_character_pairs_and_keeps_latin_words():
    assert _tokens("兔子 rabbit，奔跑", "cjk_bigram") == Counter(
        {"兔子": 1, "rabbit": 1, "奔跑": 1}
    )
    assert _tokens("兔", "cjk_bigram") == Counter({"兔": 1})


def test_cjk_bigram_penalizes_reversed_character_order_where_char_mode_does_not():
    left = "大兔子走进草地。"
    reversed_order = "大兔子出走进草地。"
    swapped = "大兔子出进走草地。"

    assert _f1(left, swapped, "cjk_char") == pytest.approx(
        _f1(left, reversed_order, "cjk_char"), abs=1e-9
    )
    assert _f1(left, swapped, "cjk_bigram") < _f1(left, reversed_order, "cjk_bigram")
    assert _f1(left, left, "cjk_bigram") == 1.0


def test_evaluate_record_and_dataset_propagate_explicit_tokenizer_and_default_to_char():
    from videocap.eval import evaluate_dataset

    record = _record()
    default = evaluate_record(record, record)
    bigram = evaluate_record(record, record, tokenizer="cjk_bigram")
    assert default == bigram  # identical text scores 1/0 under both tokenizers
    dataset = evaluate_dataset([record], [record], tokenizer="cjk_bigram")
    assert dataset["tokenizer"] == "cjk_bigram"
    assert evaluate_dataset([record], [record])["tokenizer"] == "cjk_char"
    with pytest.raises(ValueError, match="unknown tokenizer"):
        evaluate_record(record, record, tokenizer="word")


def test_cli_eval_tokenizer_option_is_recorded_in_report(tmp_path):
    from videocap.cli import main
    from videocap.io import atomic_write_jsonl

    record = _record(video_id="demo")
    record["captions"] = {key: "兔子走进草地。" for key in record["captions"]}
    record["events"][0]["caption"] = "兔子走进草地。"
    candidates = tmp_path / "c.jsonl"
    references = tmp_path / "r.jsonl"
    atomic_write_jsonl(candidates, [record])
    atomic_write_jsonl(references, [record])
    output = tmp_path / "report.json"

    assert (
        main(
            [
                "eval",
                str(candidates),
                str(references),
                "--output",
                str(output),
                "--tokenizer",
                "cjk_bigram",
            ]
        )
        == 0
    )
    assert json.loads(output.read_text())["tokenizer"] == "cjk_bigram"
