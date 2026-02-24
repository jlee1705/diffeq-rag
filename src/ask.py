from agent import agent

def _render_content(content) -> str:
    """Normalize LangChain message content to human-readable text."""
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    # Rich content blocks: [{'type': 'text', 'text': '...'}, ...]
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                ptype = part.get("type")
                if ptype == "text":
                    out.append(part.get("text", ""))
                else:
                    out.append(f"[{ptype}] {part}")
            else:
                out.append(str(part))
        return "\n".join([x for x in out if x])

    # Fallback
    return str(content)

def main():
    print("Diffeq tutor ready. Type 'quit' to exit.\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() in {"quit", "exit"}:
            break

        result = agent.invoke({"messages": [("user", user_text)]})

        msgs = result.get("messages", [])
        if msgs:
            last = msgs[-1]
            content = getattr(last, "content", None)
            if content is None and isinstance(last, tuple) and len(last) == 2:
                content = last[1]

            print("\nTutor:\n" + _render_content(content) + "\n")
        else:
            print("\nTutor:", result, "\n")

if __name__ == "__main__":
    main()