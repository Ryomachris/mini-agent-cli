"""Interactive chat and agent session control flow."""

from collections.abc import Sequence

from . import rendering
from .agent import AgentSession, AgentStopReason
from .checkpoints import WorkspaceCheckpointStore
from .conversation import Conversation
from .llm import HistoryItem, LLMError, TokenUsage
from .permissions import DefaultPermissionPolicy, ExecutionMode
from .repl_input import (
    InputHistory,
    InputHistoryError,
    LineReader,
    PromptStatus,
    ReadlineBridge,
    read_prompt,
)
from .sessions import SessionError, SessionStatus, SessionTracker


def _auto_save(
    tracker: SessionTracker | None,
    history: Sequence[HistoryItem],
    *,
    seen_call_ids: frozenset[str] = frozenset(),
    usage: TokenUsage | None = None,
) -> None:
    if tracker is None:
        return
    try:
        tracker.save_if_auto(history, seen_call_ids=seen_call_ids, usage=usage)
    except SessionError as exc:
        rendering.show_warning(f"Could not save session: {exc}")


def _handle_save(
    tracker: SessionTracker | None,
    history: Sequence[HistoryItem],
    *,
    seen_call_ids: frozenset[str] = frozenset(),
    usage: TokenUsage | None = None,
) -> None:
    if tracker is None:
        rendering.show_error("Session persistence is not enabled.")
        return
    try:
        path = tracker.save(history, seen_call_ids=seen_call_ids, usage=usage)
    except SessionError as exc:
        rendering.show_error(str(exc))
    else:
        rendering.show_session_saved(tracker.session_id, path)


def _handle_sessions(tracker: SessionTracker | None) -> None:
    if tracker is None:
        rendering.show_error("Session persistence is not enabled.")
        return
    try:
        items = tracker.list_recent()
    except SessionError as exc:
        rendering.show_error(str(exc))
    else:
        rendering.show_sessions_list(
            items,
            current_session_id=(
                tracker.session_id if tracker.saved_path is not None else None
            ),
        )


def _handle_history(history: InputHistory | None) -> None:
    rendering.show_input_history(
        history.recent(20) if history is not None else [],
        persisted=history.persisted if history is not None else False,
    )


def _record_input_history(
    history: InputHistory | None,
    readline_bridge: ReadlineBridge,
    text: str,
) -> None:
    if history is None:
        readline_bridge.record(text)
        return
    try:
        recorded = history.record(text)
    except InputHistoryError as exc:
        rendering.show_warning(f"Could not save input history: {exc}")
        return
    if recorded:
        readline_bridge.record(text)


def _plain_status(
    conversation: Conversation, tracker: SessionTracker | None
) -> SessionStatus:
    if tracker is not None:
        return tracker.build_status(
            turn_count=conversation.turn_count(),
            history_items=len(conversation.messages),
            usage=conversation.total_usage,
        )
    return SessionStatus(
        session_id="ephemeral",
        mode="chat",
        model=None,
        workspace_root=None,
        auto_save=False,
        saved=False,
        path=None,
        turn_count=conversation.turn_count(),
        history_items=len(conversation.messages),
        usage=conversation.total_usage,
    )


def _agent_status(
    session: AgentSession,
    tracker: SessionTracker | None,
    policy: DefaultPermissionPolicy | None = None,
    checkpoints: WorkspaceCheckpointStore | None = None,
) -> SessionStatus:
    execution_mode = policy.mode.value if policy is not None else None
    session_approval_count = (
        len(policy.session_approvals)
        if policy is not None and policy.session_approvals is not None
        else None
    )
    checkpoint_turns = checkpoints.turn_count if checkpoints is not None else None
    if tracker is not None:
        return tracker.build_status(
            turn_count=session.turn_count(),
            history_items=len(session.history),
            usage=session.total_usage,
            context_bytes=session.context_size_bytes(),
            max_context_bytes=session.max_context_bytes,
            max_requests=session.max_requests,
            max_tool_calls=session.max_tool_calls,
            execution_mode=execution_mode,
            session_approval_count=session_approval_count,
            checkpoint_turns=checkpoint_turns,
        )
    return SessionStatus(
        session_id="ephemeral",
        mode="tools",
        model=None,
        workspace_root=None,
        auto_save=False,
        saved=False,
        path=None,
        turn_count=session.turn_count(),
        history_items=len(session.history),
        usage=session.total_usage,
        context_bytes=session.context_size_bytes(),
        max_context_bytes=session.max_context_bytes,
        max_requests=session.max_requests,
        max_tool_calls=session.max_tool_calls,
        execution_mode=execution_mode,
        session_approval_count=session_approval_count,
        checkpoint_turns=checkpoint_turns,
    )


def _handle_mode_command(
    args: Sequence[str], policy: DefaultPermissionPolicy | None
) -> None:
    if policy is None:
        rendering.show_error("Tool mode is not available in this session.")
        return
    if not args:
        rendering.show_mode(policy.mode)
        return
    if len(args) != 1:
        rendering.show_error("Usage: /mode [edit|read-only]")
        return
    raw_mode = args[0].lower()
    if raw_mode == ExecutionMode.EDIT.value:
        target = ExecutionMode.EDIT
    elif raw_mode == ExecutionMode.READ_ONLY.value:
        target = ExecutionMode.READ_ONLY
    else:
        rendering.show_error("Usage: /mode [edit|read-only]")
        return
    previous = policy.mode
    cleared = policy.set_mode(target)
    rendering.show_mode(
        policy.mode,
        changed=(previous is not target),
        cleared_approvals=cleared,
    )


def _handle_permissions_command(
    args: Sequence[str], policy: DefaultPermissionPolicy | None
) -> None:
    if policy is None:
        rendering.show_error("Session approvals are not available in this session.")
        return
    if not args:
        rules = (
            policy.session_approvals.list_rules()
            if policy.session_approvals is not None
            else ()
        )
        rendering.show_permissions(policy.mode, rules)
        return
    if len(args) == 1 and args[0].lower() == "clear":
        cleared = policy.clear_session_approvals()
        rendering.show_permissions_cleared(cleared)
        return
    rendering.show_error("Usage: /permissions [clear]")


def _handle_plain_command(
    command: str,
    conversation: Conversation,
    tracker: SessionTracker | None,
    history: InputHistory | None = None,
) -> bool:
    """Handle one slash command in plain chat. Return True to exit the REPL."""
    parts = command.split()
    verb = parts[0] if parts else ""
    if command == "/exit":
        return True
    if command == "/help":
        rendering.show_help(tools=False)
    elif command == "/status":
        rendering.show_session_status(_plain_status(conversation, tracker))
    elif command == "/save":
        _handle_save(
            tracker,
            conversation.messages,
            usage=conversation.total_usage,
        )
    elif command == "/sessions":
        _handle_sessions(tracker)
    elif command == "/history":
        _handle_history(history)
    elif command == "/compact":
        rendering.show_error("Compaction is only available in chat --tools.")
    elif verb == "/mode":
        rendering.show_error("Tool mode is only available in chat --tools.")
    elif verb == "/permissions":
        rendering.show_error("Session approvals are only available in chat --tools.")
    elif verb == "/changes":
        rendering.show_error("File change tracking is only available in chat --tools.")
    elif verb == "/undo":
        rendering.show_error("Undo is only available in chat --tools.")
    elif command == "/clear":
        conversation.clear()
        if tracker is not None:
            tracker.reset()
        rendering.show_cleared()
    else:
        rendering.show_error("Unknown command. Type /help for available commands.")
    return False


def _handle_agent_command(
    command: str,
    session: AgentSession,
    tracker: SessionTracker | None,
    history: InputHistory | None = None,
    policy: DefaultPermissionPolicy | None = None,
    checkpoints: WorkspaceCheckpointStore | None = None,
) -> bool:
    """Handle one slash command in chat --tools. Return True to exit the REPL."""
    parts = command.split()
    verb = parts[0] if parts else ""
    if command == "/exit":
        return True
    if command == "/help":
        rendering.show_help(tools=True)
    elif command == "/status":
        rendering.show_session_status(
            _agent_status(session, tracker, policy=policy, checkpoints=checkpoints)
        )
    elif command == "/save":
        _handle_save(
            tracker,
            session.history,
            seen_call_ids=session.seen_call_ids,
            usage=session.total_usage,
        )
    elif command == "/sessions":
        _handle_sessions(tracker)
    elif command == "/history":
        _handle_history(history)
    elif verb == "/mode":
        _handle_mode_command(parts[1:], policy)
    elif verb == "/permissions":
        _handle_permissions_command(parts[1:], policy)
    elif verb == "/changes":
        if len(parts) > 2:
            rendering.show_error("Usage: /changes [path]")
        elif checkpoints is None:
            rendering.show_error(
                "File change tracking is not available in this session."
            )
        else:
            path_filter = parts[1] if len(parts) == 2 else None
            try:
                summary = checkpoints.build_changes_summary(path_filter=path_filter)
            except ValueError as exc:
                rendering.show_error(str(exc))
            else:
                rendering.show_changes(summary)
    elif verb == "/undo":
        if len(parts) != 1:
            rendering.show_error("Usage: /undo")
        elif checkpoints is None:
            rendering.show_error("Undo is not available in this session.")
        elif policy is not None and policy.mode is ExecutionMode.READ_ONLY:
            rendering.show_error(
                "Cannot undo file changes in read-only mode. Switch with /mode edit first."
            )
        else:
            rendering.show_undo_result(checkpoints.undo_last_turn())
    elif command == "/compact":
        compacted = session.compact()
        if compacted is None:
            rendering.show_nothing_to_compact()
        else:
            before_bytes, after_bytes = compacted
            rendering.show_manual_compacted(before_bytes, after_bytes)
            if tracker is not None:
                try:
                    tracker.save_if_persisted_and_auto(
                        session.history,
                        seen_call_ids=session.seen_call_ids,
                        usage=session.total_usage,
                    )
                except SessionError as exc:
                    rendering.show_warning(f"Could not update saved session: {exc}")
    elif command == "/clear":
        cleared_checkpoints = checkpoints.turn_count if checkpoints is not None else 0
        session.clear()
        if checkpoints is not None and checkpoints.turn_count > 0:
            checkpoints.clear()
        cleared_approvals = (
            policy.clear_session_approvals() if policy is not None else 0
        )
        if tracker is not None:
            tracker.reset()
        rendering.show_cleared(
            cleared_approvals=cleared_approvals,
            cleared_checkpoints=cleared_checkpoints,
        )
    else:
        rendering.show_error("Unknown command. Type /help for available commands.")
    return False


def run_repl(
    conversation: Conversation,
    *,
    stream: bool = False,
    tracker: SessionTracker | None = None,
    history: InputHistory | None = None,
    read_line: LineReader | None = None,
) -> None:
    rendering.show_welcome()
    with ReadlineBridge(history) as readline_bridge:
        try:
            while True:
                prompt_result = read_prompt(read_line)
                if prompt_result.status is PromptStatus.EOF:
                    break
                if prompt_result.status is PromptStatus.CANCELLED:
                    rendering.show_multiline_cancelled()
                    continue
                if prompt_result.status is PromptStatus.TOO_LARGE:
                    rendering.show_error(prompt_result.error or "Input is too large.")
                    continue
                text = prompt_result.text
                command = text.strip()
                if not command:
                    continue
                if prompt_result.allow_slash_command and command.startswith("/"):
                    if _handle_plain_command(command, conversation, tracker, history):
                        break
                    continue
                _record_input_history(history, readline_bridge, text)
                writer = rendering.StreamReplyWriter() if stream else None
                try:
                    response = conversation.send(
                        text,
                        on_text_delta=writer.write if writer is not None else None,
                    )
                except LLMError as exc:
                    if writer is not None:
                        writer.finish()
                    rendering.show_error(str(exc))
                    continue
                except KeyboardInterrupt:
                    if writer is not None:
                        writer.finish()
                    raise
                if writer is not None and writer.has_output:
                    writer.finish()
                else:
                    rendering.show_reply(response.text)
                _auto_save(
                    tracker,
                    conversation.messages,
                    usage=conversation.total_usage,
                )
        except (EOFError, KeyboardInterrupt):
            pass
    rendering.show_goodbye()


def run_agent_repl(
    session: AgentSession,
    *,
    stream_renderer: rendering.AgentStreamRenderer | None = None,
    tracker: SessionTracker | None = None,
    history: InputHistory | None = None,
    read_line: LineReader | None = None,
    policy: DefaultPermissionPolicy | None = None,
    checkpoints: WorkspaceCheckpointStore | None = None,
) -> None:
    rendering.show_welcome()
    with ReadlineBridge(history) as readline_bridge:
        while True:
            prompt_result = read_prompt(read_line)
            if prompt_result.status is PromptStatus.EOF:
                break
            if prompt_result.status is PromptStatus.CANCELLED:
                rendering.show_multiline_cancelled()
                continue
            if prompt_result.status is PromptStatus.TOO_LARGE:
                rendering.show_error(prompt_result.error or "Input is too large.")
                continue
            text = prompt_result.text
            command = text.strip()
            if not command:
                continue
            if prompt_result.allow_slash_command and command.startswith("/"):
                if _handle_agent_command(
                    command,
                    session,
                    tracker,
                    history,
                    policy=policy,
                    checkpoints=checkpoints,
                ):
                    break
                continue
            _record_input_history(history, readline_bridge, text)
            if stream_renderer is not None:
                stream_renderer.reset_turn()
            try:
                result = session.send(text)
            except KeyboardInterrupt:
                if stream_renderer is not None:
                    stream_renderer.finish_turn()
                rendering.show_turn_aborted("Turn interrupted.", session.last_outcomes)
                continue
            except Exception:
                if stream_renderer is not None:
                    stream_renderer.finish_turn()
                # Unexpected provider or I/O errors can contain private request data.
                rendering.show_turn_aborted("Turn failed.", session.last_outcomes)
                continue

            if stream_renderer is not None:
                stream_renderer.finish_turn()

            if (
                result.stop_reason is AgentStopReason.COMPLETED
                and result.answer is not None
            ):
                if result.context_compacted:
                    rendering.show_compacted()
                rendering.show_usage(result.usage)
                rendering.show_turn_outcomes(result.outcomes)
                if stream_renderer is None or not stream_renderer.streamed_last_request:
                    rendering.show_agent_reply(result.answer)
                _auto_save(
                    tracker,
                    session.history,
                    seen_call_ids=session.seen_call_ids,
                    usage=session.total_usage,
                )
            else:
                rendering.show_incomplete_turn(result)
    rendering.show_goodbye()
