from pipeline import run_research_pipeline


def main():
    topic = input("\nEnter a research topic: ").strip()
    if not topic:
        raise ValueError("Research topic cannot be empty.")

    state = run_research_pipeline(topic)
    print(f"\nResearch artifacts saved to: {state['output_dir']}")


if __name__ == "__main__":
    main()
