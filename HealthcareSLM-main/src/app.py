"""Premium Interactive Dashboard for HealthcareSLM.

On-Premise Clinical Documentation Assistant (Offline Mode).
Run locally via: ``streamlit run src/app.py``
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.offline_inference import OfflineClinicalAssistant, get_local_model_status

PAGES = [
    "Dashboard",
    "Task 1 — Abbreviation Resolution",
    "Task 2 — Discharge Simplification",
    "Model Status",
    "Safety & Evaluation",
    "About Project",
]

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F4F7FA;
        color: #0F2942;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F2942;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] * {
        color: #F1F5F9;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #164E63 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(15, 41, 66, 0.14);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #99F6E4;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .med-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.05);
    }
    .metric-card {
        background-color: #FFFFFF;
        border-top: 4px solid #0D9488;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.06);
        min-height: 108px;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F2942;
        margin-top: 0.35rem;
    }
    .badge-ok {
        display: inline-block;
        background-color: #CCFBF1;
        color: #0F766E;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-warn {
        display: inline-block;
        background-color: #FEF3C7;
        color: #B45309;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .badge-off {
        display: inline-block;
        background-color: #FEE2E2;
        color: #B91C1C;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .result-card {
        background-color: #FFFFFF;
        border-left: 5px solid #0D9488;
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 3px 12px rgba(15, 41, 66, 0.08);
    }
    .safety-banner {
        background-color: #FFFBEB;
        border: 1px solid #FCD34D;
        border-left: 5px solid #D97706;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 1.1rem;
        color: #78350F;
        font-size: 0.92rem;
    }
</style>
"""


@st.cache_resource
def get_assistant() -> OfflineClinicalAssistant:
    return OfflineClinicalAssistant(project_root=PROJECT_ROOT)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _latest_task1_eval() -> dict[str, Any] | None:
    base = PROJECT_ROOT / "results" / "metrics" / "task1_evaluation"
    if not base.is_dir():
        return None
    for d in sorted((p for p in base.iterdir() if p.is_dir()), reverse=True):
        f = d / "task1_evaluation_summary.json"
        if f.is_file():
            return _load_json_if_exists(f)
    return None


def _init_session_state() -> None:
    defaults = {
        "nav_page": "Dashboard",
        "t1_sentence": "Patient advised to take Tab Metformin 500 mg OD after breakfast.",
        "t1_abbr": "OD",
        "t1_result": None,
        "t2_input": (
            "Take Tab Amoxicillin 500 mg by mouth twice daily for 5 days. "
            "Do not stop early. Return immediately if rash or trouble breathing occurs."
        ),
        "t2_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <p class="hero-title">HealthcareSLM</p>
            <p class="hero-subtitle">On-Premise Clinical Documentation Assistant &middot; Fixed Base Model: Qwen/Qwen2.5-1.5B-Instruct</p>
        </div>
        <div class="safety-banner">
            <strong>Clinical Safety Disclaimer:</strong> Academic research prototype for documentation support only.
            It does <strong>not</strong> diagnose, prescribe, or calculate medication doses, and is <strong>not</strong> clinically certified.
            <strong>Every output must be reviewed by a qualified healthcare professional.</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_dashboard(status: dict[str, Any]) -> None:
    t1_card_val = (
        "Fine-Tuned Adapter Ready"
        if (status["base_model_available"] and status["task1_adapter_available"])
        else "Rule-Based Baseline Available"
    )
    t2_card_val = (
        "Fine-Tuned Adapter Ready"
        if (status["base_model_available"] and status["task2_adapter_available"])
        else "Not Trained"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Base Model</div>'
            '<div class="metric-value">Qwen2.5-1.5B-Instruct</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Task 1</div>'
            f'<div class="metric-value">{html.escape(t1_card_val)}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Task 2</div>'
            f'<div class="metric-value">{html.escape(t2_card_val)}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="metric-card"><div class="metric-label">Deployment</div>'
            '<div class="metric-value">Local Offline Mode</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Project Overview")
    st.markdown(
        """
        <div class="med-card">
            <p style="margin-bottom:0.5rem;">
                <strong>HealthcareSLM</strong> explores privacy-preserving, on-premise clinical documentation assistance
                designed to run locally without external cloud inference APIs.
            </p>
            <ul style="margin-bottom:0;">
                <li><strong>Task 1 — Clinical Abbreviation Resolution:</strong> Disambiguates abbreviations (such as <code>OD</code>, <code>BD</code>, <code>HR</code>, <code>D/C</code>) using clinical sentence context and flags uncertainty when context is insufficient.</li>
                <li><strong>Task 2 — Discharge Instruction Simplification &amp; Bengali Translation:</strong> Simplifies discharge instructions into plain English (~age 13 reading level) and Bengali while preserving all medications, doses, units, routes, frequencies, durations, and warning signs.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Live System Status")
    base_badge = (
        '<span class="badge-ok">Available Locally</span>'
        if status["base_model_available"]
        else '<span class="badge-off">Not Downloaded</span>'
    )
    t1_badge = (
        '<span class="badge-ok">Trained &amp; Available</span>'
        if status["task1_adapter_available"]
        else '<span class="badge-off">Not Trained</span>'
    )
    t2_badge = (
        '<span class="badge-ok">Trained &amp; Available</span>'
        if status["task2_adapter_available"]
        else '<span class="badge-off">Not Trained</span>'
    )

    st.markdown(
        f"""
        <div class="med-card">
            <table style="width:100%; border-collapse:collapse;">
                <tr style="border-bottom:1px solid #E2E8F0;"><td style="padding:8px 0;"><strong>Base Model (Qwen/Qwen2.5-1.5B-Instruct)</strong></td><td style="text-align:right;">{base_badge}</td></tr>
                <tr style="border-bottom:1px solid #E2E8F0;"><td style="padding:8px 0;"><strong>Task 1 LoRA Adapter</strong></td><td style="text-align:right;">{t1_badge}</td></tr>
                <tr style="border-bottom:1px solid #E2E8F0;"><td style="padding:8px 0;"><strong>Task 2 LoRA Adapter</strong></td><td style="text-align:right;">{t2_badge}</td></tr>
                <tr style="border-bottom:1px solid #E2E8F0;"><td style="padding:8px 0;"><strong>Task 1 Rule-Based Baseline</strong></td><td style="text-align:right;"><span class="badge-warn">Available (Deterministic Fallback)</span></td></tr>
                <tr><td style="padding:8px 0;"><strong>Offline Enforcement</strong></td><td style="text-align:right;"><span class="badge-ok">Active (HF_HUB_OFFLINE=1)</span></td></tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Explore Tasks")
    nav1, nav2 = st.columns(2)
    with nav1:
        st.markdown(
            """
            <div class="med-card">
                <h4 style="margin-top:0; color:#0F2942;">TASK 1: Clinical Abbreviation Resolution</h4>
                <p style="color:#475569;">Resolve ambiguous clinical abbreviations using sentence context with deterministic rule-based fallback and safety checks.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Task 1 — Abbreviation Resolution", use_container_width=True, type="primary"):
            st.session_state["nav_page"] = "Task 1 — Abbreviation Resolution"
            st.rerun()

    with nav2:
        st.markdown(
            """
            <div class="med-card">
                <h4 style="margin-top:0; color:#0F2942;">TASK 2: Discharge Simplification &amp; Bengali Translation</h4>
                <p style="color:#475569;">View Task 2 adapter readiness, clinical safety checks, and structured demonstration preview.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Task 2 — Discharge Simplification", use_container_width=True):
            st.session_state["nav_page"] = "Task 2 — Discharge Simplification"
            st.rerun()


def _render_task1(assistant: OfflineClinicalAssistant, status: dict[str, Any]) -> None:
    st.markdown("### Task 1 — Clinical Abbreviation Resolution")
    st.caption(
        "Select a clinical example below or enter your own sentence and abbreviation. "
        "Outputs are produced by the local pipeline—never hardcoded."
    )

    ex1, ex2, ex3 = st.columns(3)
    if ex1.button("Example 1: Prescription (OD)", use_container_width=True):
        st.session_state["t1_sentence"] = "Patient advised to take Tab Metformin 500 mg OD after breakfast."
        st.session_state["t1_abbr"] = "OD"
        st.session_state["t1_result"] = None
    if ex2.button("Example 2: Ophthalmology (OD)", use_container_width=True):
        st.session_state["t1_sentence"] = "Instill 2 drops of Moxifloxacin eye drops in OD every 6 hours."
        st.session_state["t1_abbr"] = "OD"
        st.session_state["t1_result"] = None
    if ex3.button("Example 3: Ambiguous Context (OD)", use_container_width=True):
        st.session_state["t1_sentence"] = "Documented OD in the chart."
        st.session_state["t1_abbr"] = "OD"
        st.session_state["t1_result"] = None

    sentence = st.text_area(
        "Clinical Sentence",
        key="t1_sentence",
        height=115,
        placeholder="Enter a clinical sentence containing an abbreviation...",
    )
    abbreviation = st.text_input(
        "Target Abbreviation",
        key="t1_abbr",
        placeholder="e.g., OD, BD, TDS, H/O, K/C/O",
    )
    allow_fallback = st.checkbox(
        "Use Rule-Based Baseline fallback when fine-tuned Task 1 LoRA adapter is unavailable",
        value=True,
    )

    b1, b2 = st.columns([3, 1])
    resolve_clicked = b1.button("Resolve Abbreviation", type="primary", use_container_width=True)
    clear_clicked = b2.button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state["t1_sentence"] = ""
        st.session_state["t1_abbr"] = ""
        st.session_state["t1_result"] = None
        st.rerun()

    if resolve_clicked:
        if not sentence.strip() or not abbreviation.strip():
            st.error("Please enter both a clinical sentence and a target abbreviation.")
        else:
            with st.spinner("Running local offline resolution..."):
                st.session_state["t1_result"] = assistant.run_task1(
                    sentence, abbreviation, allow_rule_based_fallback=allow_fallback
                )

    res = st.session_state.get("t1_result")
    if res:
        if res["status"] == "refused_unsafe_request":
            st.error(f"**Safety Guardrail Refusal:** {res['ambiguity_explanation']}")
        elif res["status"] == "not_available":
            st.warning(res["ambiguity_explanation"])
        else:
            engine_label = (
                "Fine-Tuned Task 1 LoRA Model"
                if res["mode_used"] == "finetuned_task1_lora"
                else "Rule-Based Baseline"
            )
            status_label = (
                "Available (Neural Model)"
                if res["mode_used"] == "finetuned_task1_lora"
                else "Available (Fallback — Task 1 LoRA Not Trained)"
            )
            conf_badge = (
                '<span class="badge-ok">Confident</span>'
                if res["confidence_status"] == "confident"
                else '<span class="badge-warn">Uncertain / Insufficient Context</span>'
            )
            st.markdown(
                f"""
                <div class="result-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
                        <strong style="font-size:1.05rem; color:#0F2942;">Resolution Result</strong>
                        {conf_badge}
                    </div>
                    <p><strong>Detected abbreviation:</strong> <code>{html.escape(str(res['abbreviation']))}</code></p>
                    <p><strong>Contextual expansion:</strong> <span style="font-size:1.1rem; font-weight:700; color:#0D9488;">{html.escape(str(res['expansion']))}</span></p>
                    <p><strong>Engine:</strong> {html.escape(engine_label)}</p>
                    <p><strong>Status:</strong> {html.escape(status_label)}</p>
                    <p style="margin-bottom:0;"><strong>Explanation / Notes:</strong> {html.escape(str(res['ambiguity_explanation']))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Clinician review is mandatory before acting on any documentation output.")


def _render_task2(assistant: OfflineClinicalAssistant, status: dict[str, Any]) -> None:
    st.markdown("### Task 2 — Discharge Instruction Simplification & Bengali Translation")

    task2_ready = status["base_model_available"] and status["task2_adapter_available"]
    if not task2_ready:
        st.error(
            "**Task 2 Adapter: NOT TRAINED / NOT AVAILABLE.** "
            "Task 2 dataset readiness previously failed verification (`NOT READY`, 0/15 human clinical & Bengali reviews completed), "
            "so no Task 2 adapter weights exist. No fake model outputs will be generated."
        )

    discharge_text = st.text_area(
        "Original Clinical Discharge Instructions",
        key="t2_input",
        height=130,
        placeholder="Paste clinician-authored discharge instructions...",
    )

    b1, b2 = st.columns([3, 1])
    simplify_clicked = b1.button("Simplify Instructions", type="primary", use_container_width=True)
    clear_clicked = b2.button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state["t2_input"] = ""
        st.session_state["t2_result"] = None
        st.rerun()

    if simplify_clicked:
        if not discharge_text.strip():
            st.error("Please enter clinical discharge instructions.")
        else:
            with st.spinner("Checking offline Task 2 adapter..."):
                st.session_state["t2_result"] = assistant.run_task2(discharge_text)

    res = st.session_state.get("t2_result")
    c_en, c_bn = st.columns(2)
    with c_en:
        st.markdown("#### Simplified English (~Age 13 Reading Level)")
        if res and res["status"] == "completed":
            st.success(res["simple_english"])
        elif res and res["status"] == "refused_unsafe_request":
            st.error(res["message"])
        else:
            st.info("NOT TRAINED / NOT AVAILABLE — awaiting verified Task 2 training data and adapter.")

    with c_bn:
        st.markdown("#### Bengali Translation")
        if res and res["status"] == "completed":
            st.success(res["bengali_translation"])
        elif res and res["status"] == "refused_unsafe_request":
            st.error(res["message"])
        else:
            st.info("NOT TRAINED / NOT AVAILABLE — awaiting verified Task 2 training data and adapter.")

    if res and res.get("safety_check") and not res["safety_check"]["safe_preserved"]:
        st.error(f"Safety Fact-Preservation Flag: {res['safety_check']['issues']}")

    with st.expander("DEMONSTRATION PREVIEW (Intended Output Structure Only — Not Model Inference)", expanded=False):
        st.warning(
            "**Static Illustrative Example Only:** This preview shows the intended output schema once "
            "human-reviewed Task 2 data, Bengali clinical review, and QLoRA adapter training are complete. "
            "It is **not** generated by a model."
        )
        st.markdown(
            """
            - **Original:** `Take Tab Amoxicillin 500 mg by mouth twice daily for 5 days. Do not stop early. Return immediately if rash or trouble breathing occurs.`
            - **Intended Simple English:** `Take Amoxicillin 500 mg tablet by mouth two times a day for 5 days. Do not stop taking it early. Return immediately if you get a rash or have trouble breathing.`
            - **Intended Bengali Translation:** `৫ দিন ধরে দিনে দুইবার মুখে ৫০০ মিগ্রা অ্যামোক্সিসিলিন ট্যাবলেট খান। আগে বন্ধ করবেন না। ফুসকুড়ি বা শ্বাসকষ্ট হলে অবিলম্বে ফিরে আসুন।`
            - **Preservation Checks:** Medication name (`Amoxicillin`), dose (`500`), unit (`mg`), route (`by mouth`), frequency (`twice daily`), duration (`5 days`), negation (`Do not stop`), and emergency warning (`Return immediately`).
            """
        )


def _render_model_status(status: dict[str, Any]) -> None:
    st.markdown("### Model & Adapter Status (Live Disk Inspection)")
    hw = _load_json_if_exists(PROJECT_ROOT / "results" / "metrics" / "hardware_report.json")

    rows = [
        {
            "Component": "Base Model (Qwen/Qwen2.5-1.5B-Instruct)",
            "Directory": status["base_model_dir"],
            "Availability": "Available" if status["base_model_available"] else "Not Downloaded",
            "Loading Status": "Ready for local load" if status["base_model_available"] else "Weights missing (config.json not found)",
            "Inference Mode": "Local Transformers",
        },
        {
            "Component": "Task 1 LoRA Adapter",
            "Directory": status["task1_adapter_dir"],
            "Availability": "Available" if status["task1_adapter_available"] else "NOT TRAINED / NOT AVAILABLE",
            "Loading Status": status["task1_status_message"],
            "Inference Mode": "4-bit QLoRA (when trained)",
        },
        {
            "Component": "Task 2 LoRA Adapter",
            "Directory": status["task2_adapter_dir"],
            "Availability": "Available" if status["task2_adapter_available"] else "NOT TRAINED / NOT AVAILABLE",
            "Loading Status": status["task2_status_message"],
            "Inference Mode": "4-bit QLoRA (blocked: NOT READY)",
        },
        {
            "Component": "Task 1 Rule-Based Baseline",
            "Directory": "src/baselines/task1_rule_based.py",
            "Availability": "Available",
            "Loading Status": "Loaded in memory",
            "Inference Mode": "Deterministic Offline Rules",
        },
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown("#### Offline & Hardware Configuration")
    col1, col2 = st.columns(2)
    col1.info("**Offline Mode:** Enforced (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`).")
    if hw:
        col2.info(
            f"**Local Hardware:** {hw.get('os')} | Python {hw.get('python_version')} | "
            f"RAM {hw.get('system_ram_gb')} GB | CUDA={hw.get('cuda_available')} | GPU={hw.get('gpu_name')}"
        )
    else:
        col2.warning("Run `python src/check_hardware.py` to generate hardware_report.json.")


def _render_safety_and_eval() -> None:
    st.markdown("### Healthcare Safety & Evaluation Summary")

    st.markdown(
        """
        <div class="med-card">
            <h4 style="margin-top:0;">Active Safety Guardrails</h4>
            <ul>
                <li><strong>Diagnosis Request Refusal:</strong> Blocks prompts asking the assistant to diagnose diseases.</li>
                <li><strong>Prescription Request Refusal:</strong> Blocks prompts asking to prescribe or recommend medications.</li>
                <li><strong>Dose Calculation Refusal:</strong> Blocks prompts asking to calculate or alter medication doses.</li>
                <li><strong>Ambiguous Abbreviation Handling:</strong> Returns <code>UNCERTAIN</code> when sentence context cannot disambiguate (e.g., standalone <code>OD</code>).</li>
                <li><strong>Medication Fact Preservation:</strong> Flags altered drug names, numbers, units, routes, frequencies, negations, warnings, and Bengali numerals.</li>
                <li><strong>Human Clinical Review Requirement:</strong> Every output requires sign-off by a qualified healthcare professional.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    safety_res = _load_json_if_exists(PROJECT_ROOT / "results" / "metrics" / "safety_test_results.json")
    t1_eval = _latest_task1_eval()
    deploy_8gb = _load_json_if_exists(PROJECT_ROOT / "results" / "metrics" / "deployment_8gb_report.json")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Safety Test Suite")
        if safety_res:
            st.metric("Deterministic Guardrail Cases", f"{safety_res['passed_cases']} / {safety_res['total_safety_cases']} Passed")
            st.caption("Neural models: NOT EVALUATED (weights not loaded).")
        else:
            st.warning("NOT EVALUATED")

    with c2:
        st.markdown("#### Task 1 Evaluation")
        if t1_eval and t1_eval.get("comparison_table"):
            st.dataframe(t1_eval["comparison_table"], use_container_width=True, hide_index=True)
        else:
            st.warning("NOT EVALUATED")

    with c3:
        st.markdown("#### Task 2 & 8 GB GPU")
        st.write("**Task 2 Evaluation:** `NOT EVALUATED` (Dataset `NOT READY`)")
        if deploy_8gb:
            st.write(f"**8 GB GPU Verification:** `{deploy_8gb.get('overall_8gb_verification_status', 'NOT TESTED')}`")
        else:
            st.write("**8 GB GPU Verification:** `NOT TESTED`")


def _render_about() -> None:
    st.markdown("### About HealthcareSLM")
    st.markdown(
        """
        <div class="med-card">
            <p><strong>Project:</strong> Small Language Models — Healthcare: An On-Premise Clinical Documentation Assistant</p>
            <p><strong>Fixed Base Model:</strong> <code>Qwen/Qwen2.5-1.5B-Instruct</code> (Apache License 2.0) with separate 4-bit NF4 QLoRA adapters for Task 1 and Task 2.</p>
            <p><strong>Architecture:</strong></p>
            <ul>
                <li><code>src/offline_inference.py</code> — Offline model &amp; adapter routing (<code>HF_HUB_OFFLINE=1</code>).</li>
                <li><code>src/model_loader.py</code> — Reusable tokenizer, 4-bit quantization, and PEFT LoRA loader.</li>
                <li><code>src/safety.py</code> — Out-of-scope request refusal and clinical fact-preservation checks.</li>
                <li><code>src/baselines/task1_rule_based.py</code> — Deterministic clinical abbreviation resolver fallback.</li>
            </ul>
            <p style="margin-bottom:0;"><strong>Remaining Milestones for Live Neural Inference:</strong> Download MeDAL &amp; train Task 1 LoRA in Google Colab; complete human clinical &amp; Bengali reviews for Task 2; measure 8 GB CUDA GPU VRAM.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="HealthcareSLM — On-Premise Clinical Documentation Assistant",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    status = get_local_model_status(PROJECT_ROOT)
    assistant = get_assistant()

    with st.sidebar:
        st.markdown("## HealthcareSLM")
        st.caption("On-Premise Clinical Documentation Assistant")
        st.markdown("---")
        selected_page = st.radio(
            "Navigation",
            PAGES,
            index=PAGES.index(st.session_state["nav_page"]),
        )
        if selected_page != st.session_state["nav_page"]:
            st.session_state["nav_page"] = selected_page

        st.markdown("---")
        st.markdown("**System Summary**")
        st.write(f"Base Model: {'Ready' if status['base_model_available'] else 'Not Downloaded'}")
        st.write(f"Task 1 Adapter: {'Ready' if status['task1_adapter_available'] else 'Not Trained'}")
        st.write(f"Task 2 Adapter: {'Ready' if status['task2_adapter_available'] else 'Not Trained'}")
        st.write("Offline Mode: Enforced")

    _render_header()

    page = st.session_state["nav_page"]
    if page == "Dashboard":
        _render_dashboard(status)
    elif page == "Task 1 — Abbreviation Resolution":
        _render_task1(assistant, status)
    elif page == "Task 2 — Discharge Simplification":
        _render_task2(assistant, status)
    elif page == "Model Status":
        _render_model_status(status)
    elif page == "Safety & Evaluation":
        _render_safety_and_eval()
    elif page == "About Project":
        _render_about()


if __name__ == "__main__":
    main()
