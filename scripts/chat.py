"""Chat with a NousGPT checkpoint in the terminal, in the style of llama-cli."""

import argparse
import sys
import time
from pathlib import Path

try:
    import readline  # noqa: F401  (line editing and history for input())
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

from configs.default import Config
from src.inference import Session, generate, load_tokenizer
from src.training import checkpoint_path, load_checkpoint
from tools import DEFAULT_DATA_PATH, TOOL_GUIDE, format_index_header, format_tool_result, run_tool_call_text

STOP = "\n\n"  # a blank line ends a speaker's turn in the training text
BANNER = r"""
███╗   ██╗ ██████╗ ██╗   ██╗███████╗ ██████╗ ██████╗ ████████╗
████╗  ██║██╔═══██╗██║   ██║██╔════╝██╔════╝ ██╔══██╗╚══██╔══╝
██╔██╗ ██║██║   ██║██║   ██║███████╗██║  ███╗██████╔╝   ██║
██║╚██╗██║██║   ██║██║   ██║╚════██║██║   ██║██╔═══╝    ██║
██║ ╚████║╚██████╔╝╚██████╔╝███████║╚██████╔╝██║        ██║
╚═╝  ╚═══╝ ╚═════╝  ╚═════╝ ╚══════╝ ╚═════╝ ╚═╝        ╚═╝"""
HELP = """  /regen   regenerate the last reply
  /clear   forget the conversation
  /help    show this list
  /exit    quit (or Ctrl+D)
  Ctrl+C   stop the current reply"""

TTY = sys.stdout.isatty()
GREEN, DIM, RESET = ("\033[1;32m", "\033[2m", "\033[0m") if TTY else ("", "", "")
# \001 and \002 tell readline that the colour codes take up no width.
PROMPT = f"\001{GREEN}\002> \001{RESET}\002" if TTY else "> "


def reply(
    session: Session,
    encode,
    decode,
    args,
    stop: str = STOP,
    rep_ignore: set[int] | None = None,
) -> tuple[bool, str]:
    """Stream one reply. Returns `(ended_naturally, assistant_text)`."""
    out: list[int] = []
    shown = ""
    ended = False
    evaluated = session.evaluated
    prompt_tokens = 0
    start = first = time.perf_counter()
    try:
        for token in session.stream(
            args.tokens, args.temp, args.top_k, args.rep_penalty, rep_ignore
        ):
            if not out:
                first = time.perf_counter()
                prompt_tokens = session.evaluated - evaluated
            out.append(token)
            text = decode(out)
            ended = stop in text
            if ended:
                # The last token may run past the stop marker. It is not cached yet,
                # so replace it with only the part that belongs to this turn.
                full = text[: text.index(stop) + len(stop)]
                session.ids[-1:] = encode(full[len(decode(out[:-1])) :])
                text = text[: text.index(stop)].rstrip("\n")
            elif text.endswith("\ufffd"):
                continue  # half a UTF-8 character; wait for the rest
            print(text[len(shown) :], end="", flush=True)
            shown = text
            if ended:
                break
    except KeyboardInterrupt:
        pass
    end = time.perf_counter()
    if out:
        print(
            f"\n\n{DIM}[ Prompt: {prompt_tokens} tokens, "
            f"{prompt_tokens / (first - start):.1f} t/s | "
            f"Generation: {len(out)} tokens, "
            f"{(len(out) - 1) / max(end - first, 1e-9):.1f} t/s | "
            f"Context: {len(session.ids)}/{session.block_size} ]{RESET}"
        )
    print()
    return ended, shown


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a NousGPT checkpoint.")
    parser.add_argument("--version", default=Config.version, help="Model version.")
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Explicit .pt path."
    )
    parser.add_argument("--user", default="ROMEO", help="Your speaker name.")
    parser.add_argument("--bot", default="JULIET", help="The model's speaker name.")
    parser.add_argument("--tokens", type=int, default=200, help="Max tokens per reply.")
    parser.add_argument("--temp", type=float, default=0.8, help="0 = always pick best.")
    parser.add_argument("--top-k", type=int, default=40, help="0 = no limit.")
    parser.add_argument(
        "--rep-penalty",
        type=float,
        default=1.15,
        help="Penalize repeated tokens (1.0 = off).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional one-shot prompt (skips interactive chat and prints generated text).",
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help="Enable compact @ tool loop (personal_data, calculator, datetime, web_search).",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to personal_data.json when --tools is enabled.",
    )
    parser.add_argument(
        "--max-tool-hops",
        type=int,
        default=2,
        help="Max consecutive tool calls per user message when --tools is enabled.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    path = args.checkpoint or checkpoint_path(args.version, ROOT / "models")
    if not path.exists():
        found = ", ".join(
            str(p.relative_to(ROOT / "models"))
            for p in sorted((ROOT / "models").rglob("nousgpt_*.pt"))
        )
        parser.error(f"{path} not found. In models/: {found}")
    model, saved = load_checkpoint(path, args.device)
    encode, decode = load_tokenizer(saved)
    if args.prompt is not None:
        prompt = args.prompt
        if "chars" in saved and not set(prompt) <= set(saved["chars"]):
            prompt = saved["chars"][0]
        print(
            generate(
                model, prompt, encode, decode, saved["dimensions"][0], args.device, count=args.tokens
            )
        )
        return
    use_chat_tokens = saved.get("tokenizer_type") == "hf_bpe" and len(encode("<|end|>")) == 1
    stop = "<|end|>" if use_chat_tokens else STOP
    rep_ignore = (
        {encode(t)[0] for t in ("<|user|>", "<|assistant|>", "<|end|>")}
        if use_chat_tokens
        else None
    )
    session = Session(model, saved["dimensions"][0], args.device)

    print(f"{GREEN}{BANNER}{RESET}")
    print(f"\nmodel   : {path.name}\ndevice  : {args.device}")
    print(f"context : {session.block_size} tokens")
    if args.tools:
        print(f"tools   : enabled (data={args.data_path}, max_hops={args.max_tool_hops})")
    print(f"\n{HELP}\n")

    separator = ""  # closes the previous turn if the model did not
    before_reply = None
    while True:
        try:
            message = input(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            continue
        if message == "/exit":
            return
        if message == "/help":
            print(HELP + "\n")
            continue
        if message == "/clear":
            session = Session(model, session.block_size, args.device)
            separator, before_reply = "", None
            print("Conversation cleared.\n")
            continue
        if message == "/regen":
            if before_reply is None:
                print("Nothing to regenerate.\n")
                continue
            session.restore(before_reply)
        elif message.startswith("/"):
            print(f"Unknown command: {message}\n{HELP}\n")
            continue
        else:
            if use_chat_tokens:
                if args.tools:
                    hdr = format_index_header(args.data_path)
                    user_body = (
                        f"{TOOL_GUIDE}\n{hdr}\n{message}"
                        if not session.ids
                        else f"{hdr}\n{message}"
                    )
                else:
                    user_body = message
                turn = f"{separator}<|user|>\n{user_body}\n<|assistant|>\n"
            else:
                turn = f"{separator}{args.user}:\n{message}{STOP}{args.bot}:\n"
            try:
                session.ids += encode(turn)
            except KeyError as e:
                print(f"This model's vocabulary has no character {e}.\n")
                continue
            before_reply = session.snapshot()
        print()
        ended, assistant_text = reply(session, encode, decode, args, stop=stop, rep_ignore=rep_ignore)
        separator = "" if ended else stop
        if args.tools and use_chat_tokens:
            for _ in range(max(0, args.max_tool_hops)):
                tool_res = run_tool_call_text(assistant_text, data_path=args.data_path)
                if tool_res is None:
                    break
                result_wire = format_tool_result(tool_res)
                print(f"{DIM}[tool] {result_wire}{RESET}\n")
                follow_turn = f"{separator}<|user|>\n{result_wire}\n<|assistant|>\n"
                session.ids += encode(follow_turn)
                ended, assistant_text = reply(
                    session, encode, decode, args, stop=stop, rep_ignore=rep_ignore
                )
                separator = "" if ended else stop


if __name__ == "__main__":
    main()
