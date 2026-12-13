from langgraph.graph import MessagesState


class SupportState(MessagesState):
    """Conversation state, saved by the checkpointer for each session (thread)."""

    intent: str
