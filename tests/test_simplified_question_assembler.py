"""Observable assembly behavior after removing retired holds and recovery."""

from dataclasses import FrozenInstanceError, replace
from uuid import UUID

import pytest

from interview_assistant.pipeline import question_assembler as module
from interview_assistant.pipeline.question_assembler import (
    AsrEndpoint,
    AssemblyScope,
    QuestionAssembler,
    QuestionCapacityError,
    RawAsrSegment,
    join_question_fragments,
)


@pytest.mark.parametrize("parts,expected", [
    (("Gray addresses change one bit at a time.", "Why do the bit paths matter?"),
     "Gray addresses change one bit at a time. Why do the bit paths matter?"),
    (("Why?", "How does it work?"), "Why? How does it work?"),
    (("版本用 v4.", "1"), "版本用 v4.1"),
    (("receiver.", "sample"), "receiver.sample"),
    (("What", "is FIFO?"), "What is FIFO?"),
    (("问题一？", "问题二？"), "问题一？问题二？"),
])
def test_utterance_join_preserves_english_sentence_and_technical_boundaries(parts, expected):
    assert join_question_fragments(parts) == expected


SCOPE = AssemblyScope("project", "pack", "scene")


def segment(text, *, name="u1", revision=0, start=10, end=20, scope=SCOPE):
    return RawAsrSegment(scope, "interviewer", "cloud-unscored:capture:" + name,
                         revision, "loopback", "INTERVIEWER", text, start, end,
                         confidence=None, endpoint=AsrEndpoint.CLOUD_SENTENCE_CONFIRMED)


def submit(assembler, raw, *, merge=False):
    assert assembler.ingest(raw, received_at_ms=raw.end_ms, merge_active=merge)
    question = assembler.submit(raw.end_ms, force=False, merge_active=merge)
    assert question is not None
    return question


@pytest.mark.parametrize("feedback", ["", " ", "喂", "喂？", "会。", "是的", "可以", "嗯", "好的，谢谢。", "ok"])
def test_feedback_never_occupies_pending_or_blocks_next_final(feedback):
    assembler = QuestionAssembler(SCOPE)
    assert not assembler.ingest(segment(feedback))
    assert assembler.submit(20) is None
    real = submit(assembler, segment("请解释SPI时序？", name="real"))
    assert real.text == "请解释SPI时序？" and real.revision == 0


@pytest.mark.parametrize("changes", [
    {"scope": replace(SCOPE, project_id="other")},
    {"scope": replace(SCOPE, pack_epoch="other")},
    {"scope": replace(SCOPE, session_id="other")},
    {"is_final": False},
    {"source": "microphone", "speaker": "CANDIDATE"},
])
def test_stale_scope_or_noninterviewer_final_never_allocates_question(changes):
    assembler = QuestionAssembler(SCOPE)
    assert not assembler.ingest(replace(segment("有效完整问题？"), **changes))
    assert assembler.current is None and assembler.submit(20) is None


def test_confirmed_final_has_no_second_silence_wait_and_sources_are_immutable():
    assembler = QuestionAssembler(SCOPE)
    raw = segment("请解释建立时间、保持时间，并说明亚稳态？")
    question = submit(assembler, raw)
    assert UUID(question.question_id).version == 4
    assert question.last_speech_ms == raw.end_ms
    assert question.segments == (raw,) and question.raw_text == raw.raw_text
    assert question.segments[0].confidence is None
    with pytest.raises(FrozenInstanceError):
        raw.raw_text = "不得覆盖原始识别"


def test_active_supplements_keep_single_qid_and_all_subquestions_equal():
    assembler = QuestionAssembler(SCOPE)
    first = submit(assembler, segment("请介绍优势？"))
    second = submit(assembler, segment("有哪些不足？", name="u2", start=30, end=40), merge=True)
    third = submit(assembler, segment("未来三年目标呢？", name="u3", start=50, end=60), merge=True)
    assert first.question_id == second.question_id == third.question_id
    assert (first.revision, second.revision, third.revision) == (0, 1, 2)
    assert third.text == "请介绍优势？有哪些不足？未来三年目标呢？"
    assert third.raw_text == "请介绍优势？\n有哪些不足？\n未来三年目标呢？"
    independent = submit(assembler, segment("请解释异步FIFO？", name="u4", start=70, end=80))
    assert independent.question_id != third.question_id and independent.revision == 0
    assert independent.text == "请解释异步FIFO？"


def test_pending_batch_is_acoustically_ordered_and_keeps_english_word_boundary():
    assembler = QuestionAssembler(SCOPE)
    late = segment("skew?", name="u3", start=50, end=60)
    first = segment(" what is ", name="u1", start=10, end=20)
    middle = segment("clock", name="u2", start=30, end=40)
    for raw in (late, first, middle):
        assert assembler.ingest(raw)
    question = assembler.submit(60)
    assert question.text == "what is clock skew?"
    assert question.segments == (first, middle, late)
    assert first.raw_text == " what is "
    assert join_question_fragments(("第一问？", " 第二问？")) == "第一问？第二问？"


def test_same_source_replay_is_ignored_and_correction_replaces_only_its_source():
    assembler = QuestionAssembler(SCOPE)
    original = segment("解释SPI。")
    first = submit(assembler, original)
    assert not assembler.ingest(original)
    corrected = replace(original, segment_revision=2, raw_text="解释UART。")
    second = submit(assembler, corrected)
    assert first.question_id == second.question_id and second.revision == 1
    assert second.segments == (corrected,) and second.text == "解释UART。"
    assert first.text == "解释SPI。"
    assert not assembler.ingest(replace(original, segment_revision=1))
    assert not assembler.ingest(corrected)
    assert assembler.submit(100) is None


@pytest.mark.parametrize("supplement_end", [19, 20, 21])
def test_merged_endpoint_uses_every_retained_source_and_replaces_corrected_times(supplement_end):
    assembler = QuestionAssembler(SCOPE)
    original = segment("第一问？", end=20)
    first = submit(assembler, original)
    supplement = segment("还有什么？", name="supplement", start=15, end=supplement_end)
    second = submit(assembler, supplement, merge=True)
    assert second.question_id == first.question_id
    assert second.last_speech_ms == max(original.end_ms, supplement.end_ms)

    shortened = replace(original, segment_revision=1, end_ms=16)
    third = submit(assembler, shortened)
    assert third.last_speech_ms == supplement.end_ms
    assert third.segments == (shortened, supplement)
    assert not assembler.ingest(original)
    assert assembler.submit(100) is None


def test_pending_correction_does_not_duplicate_source_or_create_extra_revision():
    assembler = QuestionAssembler(SCOPE)
    raw = segment("原始片段。")
    assert assembler.ingest(raw)
    corrected = replace(raw, segment_revision=1, raw_text="更正片段。")
    assert assembler.ingest(corrected)
    question = assembler.submit(20)
    assert question.revision == 0 and question.segments == (corrected,)


def test_current_source_revision_survives_bounded_seen_eviction():
    assembler = QuestionAssembler(SCOPE)
    original = segment("较新识别。", revision=3)
    submit(assembler, original)
    for index in range(513):
        raw = segment(f"补句{index}。", name=f"extra{index}", start=index + 30, end=index + 31)
        assert assembler.ingest(raw, merge_active=True)
    full = assembler.submit(600, merge_active=True)
    assert len(full.segments) == 514
    assert not assembler.ingest(replace(original, segment_revision=2))
    assert assembler.submit(600) is None


def test_manual_hint_revision_keeps_raw_and_explicit_edit_is_separate():
    assembler = QuestionAssembler(SCOPE)
    raw = segment("识别中含有错误。")
    assert assembler.ingest(raw)
    edited = assembler.prepare_manual("人工修正完整问题。", 30)
    assert edited.text == "人工修正完整问题。" and edited.segments == (raw,)
    assert edited.raw_text == "识别中含有错误。"
    hinted = assembler.prepare_manual(edited.text, 40, revise=True)
    assert hinted.question_id == edited.question_id and hinted.revision == edited.revision + 1
    assert hinted.segments == edited.segments
    added = submit(assembler, segment("同时说明边界？", name="u2", start=50, end=60), merge=True)
    assert added.text == "人工修正完整问题。同时说明边界？"
    assert added.raw_text == "识别中含有错误。\n同时说明边界？"
    corrected = replace(raw, segment_revision=1, raw_text="后来纠正的原始识别。")
    fixed = submit(assembler, corrected)
    assert fixed.text == added.text and fixed.segments[0] == corrected


def test_new_manual_question_has_no_invented_asr_and_empty_manual_is_noop():
    assembler = QuestionAssembler(SCOPE)
    assert assembler.prepare_manual(" ", 10) is None
    first = assembler.prepare_manual("手动完整问题？", 20)
    assert first.segments == () and first.raw_text == ""
    assert assembler.prepare_manual(first.text, 30) is first
    second = assembler.prepare_manual("另一道手动问题？", 40)
    assert second.question_id != first.question_id and second.revision == 0


def test_old_question_revision_can_be_constructed_without_stealing_current_question():
    assembler = QuestionAssembler(SCOPE)
    old = submit(assembler, segment("旧问题？"))
    current = submit(assembler, segment("可靠新问题？", name="u2", start=40, end=50))
    late = segment("迟到旧补句？", name="late", start=25, end=35)
    updated = assembler._build_merged_question(old, (late,), relation="late_supplement")
    assert assembler.current is current
    assert updated.question_id == old.question_id and updated.revision == old.revision + 1
    assert updated.text == "旧问题？迟到旧补句？"
    with pytest.raises(ValueError, match="scope"):
        assembler._build_merged_question(old, (replace(late, scope=replace(SCOPE, pack_epoch="other")),),
                                         relation="late_supplement")


def test_source_count_capacity_is_atomic_for_complete_logical_union(monkeypatch):
    monkeypatch.setattr(module, "MAX_NORMAL_LOGICAL_SOURCE_SEGMENTS", 2)
    assembler = QuestionAssembler(SCOPE)
    first = submit(assembler, segment("第一问？"))
    assert assembler.ingest(segment("第二问？", name="u2"), merge_active=True)
    with pytest.raises(QuestionCapacityError, match="source_capacity"):
        assembler.ingest(segment("第三问？", name="u3"), merge_active=True)
    assert assembler.current is first and assembler.pending_text == "第二问？"
    full = assembler.submit(20)
    assert full.text == "第一问？第二问？"
    next_question = submit(assembler, segment("独立新问题？", name="u4"))
    assert next_question.question_id != full.question_id


def test_actual_source_limit_keeps_accepted_fragments_and_still_allows_new_question():
    assembler = QuestionAssembler(SCOPE)
    limit = module.MAX_NORMAL_LOGICAL_SOURCE_SEGMENTS
    source = tuple(segment(f"补问{index}？", name=f"limit-{index}", start=index, end=index + 1)
                   for index in range(limit))
    for raw in source:
        assert assembler.ingest(raw)
    overflow = segment("超出数量的补问？", name="overflow", start=limit, end=limit + 1)
    with pytest.raises(QuestionCapacityError, match="source_capacity"):
        assembler.ingest(overflow)

    complete = assembler.submit(limit)
    assert complete.segments == source
    assert complete.text == "".join(raw.raw_text for raw in source)
    new = submit(assembler, overflow)
    assert new.question_id != complete.question_id
    assert new.segments == (overflow,)


def test_utf8_question_capacity_counts_display_separators_and_does_not_advance_rejected_source(monkeypatch):
    monkeypatch.setattr(module, "_MAX_LOGICAL_BYTES", 6)
    assembler = QuestionAssembler(SCOPE)
    assert assembler.ingest(segment("abc"))
    second = segment("def", name="u2")
    with pytest.raises(QuestionCapacityError, match="text_capacity"):
        assembler.ingest(second)
    assert assembler.pending_text == "abc" and assembler.current is None
    assert assembler.ingest(replace(second, raw_text="de"))
    assert assembler.submit(20).text == "abc de"
    with pytest.raises(QuestionCapacityError, match="text_capacity"):
        assembler.prepare_manual("汉" * 3, 30)


def test_production_utf8_limit_preserves_a_full_question_and_rejects_overflow():
    assembler = QuestionAssembler(SCOPE)
    text = "汉" * 10_922 + "ab"  # 32 KiB of UTF-8 per fragment.
    sources = tuple(segment(text, name=f"size-{index}", start=index, end=index + 1) for index in range(10))
    for raw in sources:
        assert assembler.ingest(raw)
    at_limit = assembler.submit(10)
    assert at_limit.segments == sources and len(at_limit.text.encode("utf-8")) == 320 * 1024

    overflow = segment("请再说明？", name="overflow", start=10, end=11)
    with pytest.raises(QuestionCapacityError, match="text_capacity"):
        assembler.ingest(overflow, merge_active=True)
    assert assembler.current is at_limit and assembler.pending_text == ""
    assert assembler.submit(11) is None
    assert submit(assembler, overflow).segments == (overflow,)

    manual = assembler.prepare_manual(at_limit.text, 12)
    assert manual.text == at_limit.text
    with pytest.raises(QuestionCapacityError, match="text_capacity"):
        assembler.prepare_manual(at_limit.text + "x", 13)
    assert assembler.current is manual


def test_segment_capacity_refuses_before_dedupe_and_clear_reset_discard_pending(monkeypatch):
    monkeypatch.setattr(module, "_MAX_SEGMENT_BYTES", 5)
    assembler = QuestionAssembler(SCOPE)
    raw = segment("123456")
    with pytest.raises(QuestionCapacityError, match="segment_capacity"):
        assembler.ingest(raw)
    assert assembler.ingest(replace(raw, raw_text="12345"))
    assembler.clear_pending()
    assert assembler.current is None and assembler.submit(20) is None
    new_scope = replace(SCOPE, session_id="new-scene")
    assembler.reset(new_scope)
    assert not assembler.ingest(raw)
    assert assembler.ingest(replace(raw, scope=new_scope, raw_text="12345"))
    assert assembler.submit(20).scope == new_scope
