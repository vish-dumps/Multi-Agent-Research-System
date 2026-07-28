from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain
from datetime import datetime
import json
from pathlib import Path
import re
from rich import print
from tools import scrape_url


OUTPUT_DIR = Path("research_outputs")
LOW_VALUE_SCRAPE_DOMAINS = (
    "amazon.",
    "reddit.",
    "youtube.",
    "youtu.be",
    "verizon.",
)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    return slug[:60] or "research"


def _get_latest_tool_content(agent_result: dict) -> str:
    for message in reversed(agent_result.get("messages", [])):
        if getattr(message, "type", None) == "tool":
            return str(message.content)

    messages = agent_result.get("messages", [])
    return str(messages[-1].content) if messages else ""


def _extract_urls(text: str) -> list[str]:
    urls = re.findall(r"https?://[^\s)>\]]+", text)
    return [url.rstrip(".,") for url in urls]


def _prioritize_urls(urls: list[str]) -> list[str]:
    preferred = [
        url
        for url in urls
        if not any(domain in url.lower() for domain in LOW_VALUE_SCRAPE_DOMAINS)
    ]
    fallback = [url for url in urls if url not in preferred]
    return preferred + fallback


def _scrape_first_non_empty(search_results: str) -> str:
    for url in _prioritize_urls(_extract_urls(search_results)):
        content = scrape_url.invoke(url)
        if isinstance(content, str) and content.strip():
            return f"URL Used: {url}\n\n{content.strip()}"

    return ""


def _save_state(state: dict) -> None:
    output_path = Path(state["output_dir"])
    output_path.mkdir(parents=True, exist_ok=True)

    serializable_state = {
        key: value for key, value in state.items() if key != "output_dir"
    }
    (output_path / "state.json").write_text(
        json.dumps(serializable_state, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if state.get("search_results"):
        (output_path / "search_results.md").write_text(
            state["search_results"], encoding="utf-8"
        )

    if state.get("scraped_content"):
        (output_path / "scraped_content.md").write_text(
            state["scraped_content"], encoding="utf-8"
        )

    if state.get("report"):
        (output_path / "report.md").write_text(state["report"], encoding="utf-8")

    if state.get("feedback"):
        (output_path / "feedback.md").write_text(
            state["feedback"], encoding="utf-8"
        )


def _invoke_required_text(
    chain,
    inputs: dict,
    stage_name: str,
    max_attempts: int = 2,
    min_chars: int = 1,
) -> str:
    for attempt in range(1, max_attempts + 1):
        result = chain.invoke(inputs)
        if isinstance(result, str):
            result = result.strip()
            if len(result) >= min_chars:
                return result

        print(
            f"\n{stage_name} returned too little output, "
            f"retrying ({attempt}/{max_attempts})..."
        )

    raise RuntimeError(
        f"{stage_name} returned less than {min_chars} characters "
        f"after {max_attempts} attempts."
    )


def run_research_pipeline(topic: str) -> dict:

    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{_slugify(topic)}"
    state = {
        "topic": topic,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(OUTPUT_DIR / run_id),
    }

    # search agent working
    print("\n" + " =" * 50)
    print("step 1 - search agent is working ...")
    print("=" * 50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke(
        {
            "messages": [
                (
                    "user",
                    f"Find recent, reliable and detailed information about: {topic}",
                )
            ]
        }
    )
    state["search_results"] = _get_latest_tool_content(search_result)
    _save_state(state)

    print("\n search result ", state["search_results"])
    print(
        "\n stored search results in ",
        Path(state["output_dir"]) / "search_results.md",
    )

    # step 2 - reader agent
    print("\n" + " =" * 50)
    print("step 2 - Reader agent is scraping top resources ...")
    print("=" * 50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke(
        {
            "messages": [
                (
                    "user",
                    f"Based on the following search results about '{topic}', "
                    f"pick the most relevant URL and scrape it for deeper content.\n\n"
                    f"Search Results:\n{state['search_results']}",
                )
            ]
        }
    )

    state["scraped_content"] = _get_latest_tool_content(reader_result).strip()
    if not state["scraped_content"]:
        print("\nReader returned empty content, trying direct URL scrape fallback...")
        state["scraped_content"] = _scrape_first_non_empty(state["search_results"])

    if not state["scraped_content"]:
        raise RuntimeError("Reader and direct scrape fallback returned empty content.")

    _save_state(state)

    print("\nscraped content: \n", state["scraped_content"])

    # step 3 - writer chain

    print("\n" + " =" * 50)
    print("step 3 - Writer is drafting the report ...")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS : \n {state['search_results']} \n\n"
        f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
    )

    state["report"] = _invoke_required_text(
        writer_chain,
        {"topic": topic, "research": research_combined},
        "Writer",
        min_chars=1500,
    )
    _save_state(state)

    print("\n Final Report\n", state["report"])

    # critic report

    print("\n" + " =" * 50)
    print("step 4 - critic is reviewing the report ")
    print("=" * 50)

    state["feedback"] = _invoke_required_text(
        critic_chain,
        {"report": state["report"]},
        "Critic",
    )
    _save_state(state)

    print("\n critic report \n", state["feedback"])

    return state


if __name__ == "__main__":
    topic = input("\n Enter a research topic : ")
    run_research_pipeline(topic)
