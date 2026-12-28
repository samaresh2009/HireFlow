
"""
core/memory_rag.py
====================
Conversation and search history tracking for HireFlow.
 
    SearchRouter -> MemoryRAG -> Evaluator
 
Users don't search in isolation -- they search, refine, compare
candidates, and revisit resumes. Without memory, HireFlow treats every
query as brand new. With it:
 
    - Recent searches can be recalled to inform progressive refinement.
    - Viewed candidates can be tracked, enabling follow-up and avoiding
      showing the same duplicate again.
    - Simple usage analytics become possible ("you've searched for
      ML Engineers 5 times this session").
 
This turns HireFlow from a stateless tool into one with basic
conversational context.
 
Implementation note: this uses LangChain's ConversationBufferMemory,
which as of langchain>=1.0 lives in the langchain_classic package (not
langchain itself), and is marked deprecated there in favor of
RunnableWithMessageHistory. It's used here anyway because it matches
this project's intended design and is simple and sufficient for
session-level tracking -- a system built from scratch today aiming for
long-term support would more likely reach for RunnableWithMessageHistory.
"""
 
from typing import Any, Dict, List
 
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage
 
from utils import get_logger
 
logger = get_logger(__name__)
 
# get_search_history() returns at most this many of the MOST RECENT
# searches -- recent context matters far more than a full running log.
_RECENT_SEARCH_LIMIT = 5
 
 
class MemoryRAG:
    """
    Tracks searches and candidate views for the current session, and
    reports simple usage stats.
    """
 
    def __init__(self):
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
        )
        logger.info("MemoryRAG initialized with a fresh conversation buffer.")
 
    # ------------------------------------------------------------------
    # Recording actions
    # ------------------------------------------------------------------
 
    def record_search(self, query: str, results_count: int) -> None:
        """
        Record a search event as a paired human/AI message -- the same
        shape LangChain uses for a real chat exchange, which is what
        lets this buffer plug into LangChain pipelines elsewhere if
        ever needed.
        """
        self.memory.chat_memory.add_user_message(f"Search: {query}")
        self.memory.chat_memory.add_ai_message(f"Found {results_count} results")
        logger.info(f"Recorded search: {query!r} ({results_count} results)")
 
    def record_candidate_view(self, candidate_name: str) -> None:
        """Record that the user viewed a specific candidate's resume."""
        self.memory.chat_memory.add_user_message(f"Viewed candidate: {candidate_name}")
        self.memory.chat_memory.add_ai_message("Candidate interaction recorded")
        logger.info(f"Recorded candidate view: {candidate_name!r}")
 
    # ------------------------------------------------------------------
    # Retrieving history
    # ------------------------------------------------------------------
 
    def get_search_history(self) -> List[str]:
        """
        Return the most recent search queries (oldest of the batch
        first, most recent last), up to _RECENT_SEARCH_LIMIT.
        """
        queries = [
            msg.content.replace("Search: ", "", 1)
            for msg in self.memory.chat_memory.messages
            if isinstance(msg, HumanMessage) and msg.content.startswith("Search:")
        ]
        return queries[-_RECENT_SEARCH_LIMIT:]
 
    def get_viewed_candidates(self) -> List[str]:
        """
        Return every candidate name viewed this session, in the order
        they were viewed. Not one of the four methods in the original
        spec, but a natural companion to get_search_history() -- same
        filtering pattern, and record_candidate_view() already stores
        this data, so it would be wasteful not to expose it.
        """
        return [
            msg.content.replace("Viewed candidate: ", "", 1)
            for msg in self.memory.chat_memory.messages
            if isinstance(msg, HumanMessage) and msg.content.startswith("Viewed candidate:")
        ]
 
    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
 
    def get_memory_stats(self) -> Dict[str, Any]:
        """Report total message count, search count, and candidate-view count for this session."""
        messages = self.memory.chat_memory.messages
 
        search_count = sum(
            1 for msg in messages
            if isinstance(msg, HumanMessage) and msg.content.startswith("Search:")
        )
        candidate_views = sum(
            1 for msg in messages
            if isinstance(msg, HumanMessage) and msg.content.startswith("Viewed candidate:")
        )
 
        return {
            "total_messages": len(messages),
            "search_count": search_count,
            "candidate_views": candidate_views,
        }
 
    def clear(self) -> None:
        """Wipe the conversation buffer, e.g. when starting a fresh session."""
        self.memory.clear()
        logger.info("MemoryRAG buffer cleared.")
 
 
if __name__ == "__main__":
    # Quick manual smoke test:
    #   python -m core.memory_rag
    mem = MemoryRAG()
    mem.record_search("Python developer", 12)
    mem.record_search("ML Engineer", 8)
    mem.record_candidate_view("Anthony Anderson")
 
    print("Search history:", mem.get_search_history())
    print("Viewed candidates:", mem.get_viewed_candidates())
    print("Stats:", mem.get_memory_stats())