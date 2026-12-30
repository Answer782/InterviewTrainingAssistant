"""Decode current settings and report retired input keys without their values."""

from __future__ import annotations

from .answer_preferences import DEFAULT_ANSWER_LANGUAGE_PREFERENCE
from .desktop_palettes import DESKTOP_TYPOGRAPHY_FIELDS

PHONE_READER_FIELDS = ("phone_reader_font_size", "phone_reader_line_height",
                       "phone_reader_theme", "phone_reader_show_transcripts",
                       "phone_reader_update_mode", "phone_reader_wrap_code")

_FLAT_RETIRED = (
    "speaker_profile_id", "speaker_model_path", "speaker_model_manifest_path",
    "model_directory", "vad_model_path", "asr_compute_type", "asr_beam_size", "asr_allow_download",
    "asr_fallback_enabled", "asr_fallback_model",
    "asr_fallback_device", "asr_fallback_compute_type", "fallback_providers",
    "qwen_failure_confirm_seconds", "qwen_recovery_grace_seconds", "asr_switch_deadline_seconds",
    "screenshot_highest_reasoning", "cloud_usage_cost_fen_limit", "cloud_usage_confirm_research",
)
_GROUPED_RETIRED = {
    "cloud_usage": ("cost_fen_limit", "confirm_research"),
    "speaker": ("profile_id", "model_path", "manifest_path"),
    "asr": ("compute_type", "beam_size", "allow_download", "model_directory", "vad_model_path",
            "fallback_enabled", "fallback_model", "fallback_device", "fallback_compute_type"),
    "answer": ("fallback_provider", "screenshot_highest_reasoning"),
    "recovery": ("qwen_failure_confirm_seconds", "qwen_recovery_grace_seconds", "asr_switch_deadline_seconds"),
}
_GROUPED_AUTHORITY = {
    "exclude_from_capture": "root",
    "save_raw_audio": "audio",
    "audio_recovery_buffer_seconds": "audio",
    "candidate_microphone_enabled": "audio",
    "candidate_context_mode": "audio",
    "asr_enabled": "asr",
    "asr_model": "asr",
    "asr_device": "asr",
    "cloud_asr_endpoint": "asr",
    "cloud_asr_silence_ms": "asr",
    "cloud_asr_vad_model": "asr",
    "cloud_asr_context": "asr",
    "cloud_asr_vocabulary": "asr",
    "cloud_asr_project_vocabulary": "asr",
    "cloud_asr_project_languages": "asr",
    "deepseek_external_enabled": "answer",
    "web_research_enabled": "answer",
    "answer_provider_profile": "answer",
    "backup_answer_provider_profile": "answer",
    "additional_answer_provider_profiles": "answer",
    "answer_failover_seconds": "answer",
    "screenshot_answer_provider_profile": "answer",
    "screenshot_follow_answer_options": "answer",
    "screenshot_reasoning_effort": "answer",
    "screenshot_service_tier": "answer",
    "answer_material_strategy": "answer",
    "deepseek_context_history_turns": "answer",
    "deepseek_spoken_summary_enabled": "answer",
    "guardian_max_reopens": "recovery",
    "active_project_id": "session",
    "auto_start_training": "session",
    "save_session_transcript": "session",
    "mobile_web_enabled": "mobile",
    "phone_start_mode": "mobile",
    **dict.fromkeys(PHONE_READER_FIELDS, "mobile"),
}


def retired_configuration_keys(raw: dict[str, object]) -> tuple[str, ...]:
    """Report known key names only, with deterministic bounded output.

    Arbitrary keys, values, model paths and other configuration content never
    enter this receipt. Empty fields are still reported as compatibility input.
    The values are not carried into the current settings object.
    """
    keys = [key for key in _FLAT_RETIRED if key in raw]
    for group, fields in _GROUPED_RETIRED.items():
        values = raw.get(group)
        if isinstance(values, dict):
            keys.extend(f"{group}.{key}" for key in fields if key in values)
    return tuple(sorted(set(keys)))


def flatten_grouped_settings(
    raw: dict[str, object], *, default_asr_model: str, auto_scroll_speed: str
) -> dict[str, object]:
    """Read v2 grouped YAML and the previous flat format safely."""

    schema_version = raw.get("schema_version", 1)
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version < 2
        or not any(name in raw for name in (
            "audio", "asr", "answer", "speaker", "session", "mobile", "recovery", "cloud_usage"
        ))
    ):
        return {key: value for key, value in raw.items() if key not in _FLAT_RETIRED}
    values: dict[str, object] = {
        "schema_version": 2,
        "exclude_from_capture": raw.get("exclude_from_capture", True),
    }
    groups = {name: raw.get(name) for name in ("audio", "asr", "answer", "session", "mobile", "recovery")}
    audio = groups["audio"] if isinstance(groups["audio"], dict) else {}
    asr = groups["asr"] if isinstance(groups["asr"], dict) else {}
    answer = groups["answer"] if isinstance(groups["answer"], dict) else {}
    session = groups["session"] if isinstance(groups["session"], dict) else {}
    mobile = groups["mobile"] if isinstance(groups["mobile"], dict) else {}
    recovery = groups["recovery"] if isinstance(groups["recovery"], dict) else {}
    cloud_usage = raw.get("cloud_usage", {})
    if not isinstance(cloud_usage, dict):
        raise ValueError("CLOUD-USAGE-SETTINGS-INVALID")
    # Keep legacy settings in their groups without allowing a stray key to
    # satisfy or override a permission owned by a different group.
    values.update({key: value for key, value in audio.items() if _GROUPED_AUTHORITY.get(key, "audio") == "audio"})
    values.update(
        {
            "asr_enabled": asr.get("enabled", True),
            "asr_model": asr.get("primary_model", default_asr_model),
            "asr_device": "cloud",
            "cloud_asr_endpoint": asr.get("cloud_endpoint", ""),
            "cloud_asr_silence_ms": asr.get("cloud_silence_ms", 800),
            "cloud_asr_vad_model": asr.get("cloud_vad_model", "near_meeting_16k"),
            "cloud_asr_context": asr.get("cloud_context", ""),
            "cloud_asr_vocabulary": asr.get("cloud_vocabulary", []),
            "cloud_asr_project_vocabulary": asr.get("cloud_project_vocabulary", {}),
            "cloud_asr_project_languages": asr.get("cloud_project_languages", {}),
        }
    )
    values.update({
        key: value for key, value in answer.items()
        if _GROUPED_AUTHORITY.get(key, "answer") == "answer" and key not in _GROUPED_RETIRED["answer"]
    })
    values.update(
        {
            "preferred_provider": answer.get("provider", "deepseek_api"),
            "answer_detail_level": answer.get("answer_detail_level", "standard"),
            "answer_tone": answer.get("answer_tone", "natural"),
            "answer_structure": answer.get("answer_structure", "conclusion_first"),
            "answer_language_preference": answer.get("answer_language_preference", DEFAULT_ANSWER_LANGUAGE_PREFERENCE),
            "answer_project_code_languages": answer.get("answer_project_code_languages", {}),
            "active_project_id": session.get("active_project_id", "default"),
            "project_pack_epoch": session.get("project_pack_epoch", ""),
            "pack_handoff_intent": session.get("pack_handoff_intent", ""),
            "cloud_usage_deepseek_request_limit": cloud_usage.get("deepseek_request_limit", 0),
            "cloud_usage_asr_seconds_limit": cloud_usage.get("asr_seconds_limit", 0),
            "mobile_web_enabled": mobile.get("enabled", False),
            "phone_start_mode": mobile.get("start_mode", ""),
            "mobile_auto_scroll_speed": mobile.get(
                "auto_scroll_speed", auto_scroll_speed
            ),
            "recovery_mode": recovery.get("recovery_mode", "standard"),
            "guardian_max_reopens": recovery.get("guardian_max_reopens", 1),
            "heartbeat_interval_seconds": recovery.get("heartbeat_interval_seconds", 1.0),
            "heartbeat_miss_limit": recovery.get("heartbeat_miss_limit", 3),
        }
    )
    for key in ("auto_start_training", "save_session_transcript"):
        if key in session:
            values[key] = session[key]
    for group, key, field in (
        ("capacity", "profile", "capacity_profile"),
        ("diagnostics", "report_retention", "diagnostic_report_retention"),
    ):
        section = raw.get(group)
        if isinstance(section, dict) and key in section:
            values[field] = section[key]
    display = raw.get("display")
    if isinstance(display, dict):
        for key in ("desktop_color_scheme", "reading_font_size", "reading_line_height", "reading_theme", "reading_layout",
                    "screen_capture_display_id", "screen_capture_window_id", "transcript_lines",
                    "transcript_hold_when_scrolled", "window_shortcuts", "reading_wrap_code", "close_window_exits",
                    *DESKTOP_TYPOGRAPHY_FIELDS):
            if key in display:
                values[key] = display[key]
    for key in PHONE_READER_FIELDS:
        if key in mobile:
            values[key] = mobile[key]
    return {key: value for key, value in values.items() if key not in _FLAT_RETIRED}
