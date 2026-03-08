"""
Stock helper — root file.
Run: python main.py [optional initial query]
Uses DeepSeek (deepseek-chat). Set DEEPSEEK_API_KEY in .env.
Interactive chat with conversation memory. Type 'quit' or 'exit' to end.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from same folder as this script (works regardless of cwd)
load_dotenv(Path(__file__).resolve().parent / ".env")


from agent import create_stock_agent

THREAD_ID = "stock-chat"


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("Missing DEEPSEEK_API_KEY. Add it to your .env file.")
        sys.exit(1)

    agent = create_stock_agent(api_key=api_key)
    config = {"configurable": {"thread_id": THREAD_ID}}

    print("Stock analyst assistant. Type 'quit' or 'exit' to end.\n")

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print("Query:", query)
        print("-" * 50)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
        )
        last = result["messages"][-1]
        print(last.content if hasattr(last, "content") else last)
        print()

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye.")
            break
        print("-" * 50)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
        )
        last = result["messages"][-1]
        print(last.content if hasattr(last, "content") else last)
        print()


if __name__ == "__main__":
    main()
