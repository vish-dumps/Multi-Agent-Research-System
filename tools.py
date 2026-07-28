from langchain.tools import tool
from bs4 import BeautifulSoup
import requests

from dotenv import load_dotenv

from langchain_tavily import TavilySearch


load_dotenv()

tavily_search = TavilySearch(max_results=5, search_depth="advanced")


# ----------------------------WEB SEARCH TOOL -----------------------------------


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on the topics given by the user"""
    try:
        results = tavily_search.invoke({"query": query})
    except Exception as e:
        return f"Search failed: {str(e)}"

    out = []

    for r in results.get("results", []):
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        content = r.get("content", "")
        out.append(f"Title: {title}\nURL: {url}\nSnippet: {content[:300]}\n")

    if not out:
        return "No search results found."

    return "\n----\n".join(out)


# print(web_search.invoke("Latest news on CJP Protest in india"))

# --------------------SCRAPER TOOL -------------------------------


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator=" ", strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"


# print(
#     scrape_url.invoke(
#         "https://timesofindia.indiatimes.com/india/no-legal-action-firs-being-withdrawn-bihar-govt-assures-protesters-in-big-win-for-students-cjp/articleshow/132666030.cms"
#     )
# )
