from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from tools import web_search, scrape_url


load_dotenv()
llm = ChatGroq(model="qwen/qwen3.6-27b", temperature=0.2, reasoning_format="hidden")
writer_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)


# 1st agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=(
            "You are a research search agent. Always call the web_search tool "
            "before answering. Return the found titles, URLs, and snippets."
        ),
    )


# 2nd agent


def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=(
            "You are a source reader agent. Choose the most relevant URL from "
            "the user's search results. Prefer official documentation, primary "
            "sources, articles, and text pages. Avoid YouTube, Reddit, and other "
            "dynamic or social pages unless there is no better source. Call "
            "scrape_url and return the scraped content with the URL you used."
        ),
    )


# writer chain

writer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert research writer. Write clear, structured and insightful reports.",
        ),
        (
            "human",
            """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.""",
        ),
    ]
)

writer_chain = writer_prompt | writer_llm | StrOutputParser()

# critic_chain

critic_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a sharp and constructive research critic. Be honest and specific.",
        ),
        (
            "human",
            """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...""",
        ),
    ]
)

critic_chain = critic_prompt | writer_llm | StrOutputParser()
