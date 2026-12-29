"""
streamlit/app.py
=================
Streamlit web interface for HireFlow.

This is the FRONT DOOR — the interface an actual recruiter would use,
as opposed to main.py's developer-facing CLI. It wraps the exact same
HireFlowPipeline main.py uses, so there's only ONE place in the whole
project that knows how to wire ingestion -> parsing -> indexing ->
search -> evaluation together.

Clean separation, per the session's design:
    - SystemManager: setup, safe component access, never lets one
      failed component crash the whole app.
    - HireFlowUI: rendering and interaction only. Never talks to
      Pinecone or an LLM directly — only through SystemManager.

Two Streamlit-specific concerns this file has to handle that main.py
never needed to:
    1. Streamlit reruns the ENTIRE script top-to-bottom on every single
       interaction (every button click, every text input). Without
       caching, this would reconstruct the whole pipeline — a new
       Pinecone connection, a freshly-emptied BM25 index — on every
       click. @st.cache_resource solves this: the pipeline is built
       ONCE per running server and reused across every rerun.
    2. Running `streamlit run streamlit/app.py` does not automatically
       put the project root on sys.path the way `python main.py` does
       when run from the root — so core.* and main imports would fail
       without the sys.path fix below.
"""

from schema import JobDescription
from main import HireFlowPipeline
import streamlit as st
import sys
import uuid
from pathlib import Path

# Put the project root (parent of this streamlit/ folder) on sys.path,
# so "from main import HireFlowPipeline" and "from core.X import Y"
# resolve correctly regardless of how `streamlit run` was invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# SystemManager: central dependency container
# ---------------------------------------------------------------------------


class SystemManager:
    """
    Owns the one shared HireFlowPipeline instance, initializes it
    safely, and gives the UI layer checked access to it — so a failed
    Pinecone/LLM connection shows a warning banner instead of crashing
    the whole app.
    """

    def __init__(self):
        self.pipeline: HireFlowPipeline | None = None
        self.init_error: str | None = None
        self._initialize()

    def _initialize(self) -> None:
        try:
            self.pipeline = HireFlowPipeline()
        except Exception as e:
            self.init_error = str(e)

    def is_ready(self) -> bool:
        return self.pipeline is not None

    def get_component(self, name: str):
        """Safe access to one named piece of the pipeline (e.g. 'reranker', 'memory', 'evaluator'). None if not ready."""
        if not self.is_ready():
            return None
        return getattr(self.pipeline, name, None)


@st.cache_resource(show_spinner="Starting HireFlow...")
def get_system_manager() -> SystemManager:
    """
    Built exactly once per running Streamlit server, then reused
    across every rerun — see the module docstring for why this
    matters.

    Deliberately does NOT auto-load anything from data/resumes/ on
    startup. This app only ever indexes resumes a user explicitly
    uploads through render_upload_section() -- pipeline.resumes starts
    empty and stays empty until an upload happens.
    """
    return SystemManager()


# ---------------------------------------------------------------------------
# HireFlowUI: rendering and interaction only — no business logic
# ---------------------------------------------------------------------------


class HireFlowUI:
    def __init__(self, system: SystemManager):
        self.system = system

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------

    def render_sidebar(self) -> str:
        st.sidebar.title("HireFlow")

        if self.system.is_ready():
            st.sidebar.success("Status: Ready")
        else:
            st.sidebar.error("Status: Initialization failed")
            if self.system.init_error:
                st.sidebar.caption(self.system.init_error)

        memory = self.system.get_component("memory")
        if memory is not None:
            stats = memory.get_memory_stats()
            st.sidebar.metric("Searches this session", stats["search_count"])
            st.sidebar.metric("Candidates viewed", stats["candidate_views"])

        st.sidebar.divider()
        return st.sidebar.radio("Navigate", ["Search Candidates", "Memory & Evaluation"])

    # ------------------------------------------------------------------
    # Upload section
    # ------------------------------------------------------------------

    def render_upload_section(self) -> None:
        st.subheader("Upload Resumes")
        uploaded_files = st.file_uploader(
            "Upload resume PDFs", type=["pdf"], accept_multiple_files=True
        )

        if uploaded_files and st.button("Process and Index"):
            # st.file_uploader RETAINS previously selected files across
            # reruns until individually removed -- so if this isn't the
            # first click this session, uploaded_files may still include
            # files already sent to add_resumes() in an earlier click.
            # Track what's already been submitted THIS SESSION so we
            # only ever process genuinely new files, regardless of what
            # the widget is currently still showing as selected.
            already_indexed = st.session_state.setdefault(
                "indexed_filenames_this_session", set())
            files_to_process = [
                f for f in uploaded_files if f.name not in already_indexed]

            if not files_to_process:
                st.info(
                    "These file(s) were already indexed this session — nothing new to process.")
                return

            resume_dir = Path(self.system.pipeline.processor.resume_dir)
            resume_dir.mkdir(parents=True, exist_ok=True)

            new_paths = []
            for uploaded_file in files_to_process:
                destination = resume_dir / uploaded_file.name
                destination.write_bytes(uploaded_file.getvalue())
                new_paths.append(destination)
                already_indexed.add(uploaded_file.name)

            # add_resumes() parses + indexes ONLY these new files -- it
            # does not re-scan or re-parse whatever else is already
            # sitting in data/resumes/ (that's what load_and_parse_documents()
            # does, and it's meant for the one-time startup load, not
            # every subsequent upload).
            with st.spinner("Parsing and indexing..."):
                new_resumes = self.system.pipeline.add_resumes(new_paths)

            st.success(
                f"Indexed {len(new_resumes)} new resume(s) "
                f"({len(self.system.pipeline.resumes)} total now searchable)."
            )

    # ------------------------------------------------------------------
    # Search section
    # ------------------------------------------------------------------

    def render_search_section(self) -> None:
        st.subheader("Search Candidates")

        query = st.text_input("Job title or search query",
                              placeholder="e.g. staff accountant with QuickBooks")
        jd_text = st.text_area(
            "Job description (optional — improves AI evaluation)", height=100)

        col1, col2 = st.columns(2)
        with col1:
            required_skills_input = st.text_input(
                "Required skills (comma-separated)", "")
        with col2:
            # A UI default of 0 meaning "no minimum" is standard here,
            # but worth flagging: this is exactly the falsy-zero trap
            # apply_filters() is careful to avoid with an explicit
            # `is not None` check. We use `> 0` below, deliberately,
            # rather than a bare `min_experience or None`.
            min_experience = st.number_input(
                "Minimum years of experience", min_value=0, value=0, step=1)

        if st.button("Search", type="primary") and query:
            required_skills = [
                s.strip() for s in required_skills_input.split(",") if s.strip()]
            min_experience_filter = min_experience if min_experience > 0 else None

            with st.spinner("Searching..."):
                results = self.system.pipeline.search_candidates(
                    query,
                    jd_context=jd_text,
                    required_skills=required_skills or None,
                    min_experience=min_experience_filter,
                )

            # An ad-hoc JobDescription built from the SAME criteria the
            # recruiter just searched with, so "Evaluate against this
            # job" (below) scores candidates against exactly what was
            # asked for, without needing a separate JD upload flow.
            st.session_state["last_results"] = results
            st.session_state["last_jd"] = JobDescription(
                jd_id=str(uuid.uuid4()),
                title=query,
                text=jd_text or query,
                required_skills=required_skills,
                min_experience=min_experience_filter,
            )

        self._render_results()

    def _render_results(self) -> None:
        results = st.session_state.get("last_results")
        if not results:
            return

        st.markdown(f"**{len(results)} candidate(s) found**")

        for result in results:
            score = result.get("score") or 0.0
            with st.expander(f"{result.get('name', 'Unknown')} — score {score:.3f}"):
                metadata = result.get("metadata", {})
                st.write(
                    "**Skills:**", ", ".join(metadata.get("skills") or []) or "None listed")
                st.write("**Location:**", metadata.get("location") or "Unknown")
                st.write("**Experience:**",
                         metadata.get("experience"), "years")

                candidate_id = result.get("candidate_id", "unknown")
                col1, col2 = st.columns(2)

                with col1:
                    if st.button("View resume", key=f"view_{candidate_id}"):
                        memory = self.system.get_component("memory")
                        if memory is not None:
                            memory.record_candidate_view(
                                result.get("name", "Unknown"))
                        st.text(result.get("text", "")[
                                :2000] or "No resume text available.")

                with col2:
                    if st.button("Evaluate against this job", key=f"eval_{candidate_id}"):
                        self._render_evaluation(result)

    def _render_evaluation(self, result: dict) -> None:
        """
        Runs the FULL ReRanker (not SearchRouter's lighter llm_rerank())
        against the ad-hoc JobDescription built at search time — this
        is the deep, structured fit-scoring path, on demand, per
        candidate, exactly where the session's design intends it.
        """
        jd = st.session_state.get("last_jd")
        reranker = self.system.get_component("reranker")
        if jd is None or reranker is None:
            st.warning("Run a search first.")
            return

        with st.spinner("Evaluating..."):
            evaluations = reranker.re_rank_candidates([result], jd)

        if not evaluations:
            st.warning("Could not evaluate this candidate.")
            return

        evaluation = evaluations[0]
        st.metric("Fit score", evaluation.fit_score)

        st.write("**Strengths**")
        for s in evaluation.strengths:
            st.write(f"- {s}")

        st.write("**Gaps**")
        for g in evaluation.gaps:
            st.write(f"- {g}")

        if evaluation.risks:
            st.write("**Risks**")
            for r in evaluation.risks:
                st.write(f"- {r}")

        st.caption(evaluation.summary)

    # ------------------------------------------------------------------
    # Memory & Evaluation page
    # ------------------------------------------------------------------

    def render_memory_and_evaluation_page(self) -> None:
        st.subheader("Memory & Evaluation")

        memory = self.system.get_component("memory")
        if memory is not None:
            stats = memory.get_memory_stats()
            col1, col2, col3 = st.columns(3)
            col1.metric("Total interactions", stats["total_messages"])
            col2.metric("Searches", stats["search_count"])
            col3.metric("Candidate views", stats["candidate_views"])

            st.write("**Recent searches**")
            history = memory.get_search_history()
            if history:
                for q in history:
                    st.write(f"- {q}")
            else:
                st.caption("No searches recorded yet this session.")

        st.divider()
        st.write("### RAG Quality Check")
        eval_query = st.text_input("Query to evaluate", key="eval_query")
        eval_skills_input = st.text_input(
            "Expected skills (comma-separated)", key="eval_skills")

        if st.button("Run RAGAS evaluation") and eval_query:
            expected_skills = [s.strip()
                               for s in eval_skills_input.split(",") if s.strip()]
            evaluator = self.system.get_component("evaluator")

            with st.spinner("Running RAGAS evaluation..."):
                metrics = evaluator.evaluate_search_quality(
                    eval_query, expected_skills)

            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Relevancy", f"{metrics.answer_relevancy:.2f}")
            col2.metric("Precision", f"{metrics.context_precision:.2f}")
            col3.metric("Faithfulness", f"{metrics.faithfulness:.2f}")
            col4.metric("Correctness", f"{metrics.answer_correctness:.2f}")
            col5.metric("Overall", f"{metrics.overall_score:.2f}")

        if st.button("Export evaluation history to CSV"):
            evaluator = self.system.get_component("evaluator")
            if evaluator is not None and evaluator.export_evaluations():
                st.success("Exported to evaluation_history.csv")
            else:
                st.warning("No evaluations recorded yet.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="HireFlow",
                       page_icon=":briefcase:", layout="wide")

    system = get_system_manager()
    ui = HireFlowUI(system)

    page = ui.render_sidebar()

    if not system.is_ready():
        st.error(
            "HireFlow couldn't start up correctly — check your .env file "
            "(GEMINI_API_KEY / PINECONE_API_KEY) and refresh the page."
        )
        if system.init_error:
            st.caption(f"Details: {system.init_error}")
        return

    st.title("HireFlow — AI-Powered Recruitment")

    if page == "Search Candidates":
        ui.render_upload_section()
        st.divider()
        ui.render_search_section()
    elif page == "Memory & Evaluation":
        ui.render_memory_and_evaluation_page()


if __name__ == "__main__":
    main()
