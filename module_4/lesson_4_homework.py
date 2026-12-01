from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_quickjs import CodeInterpreterMiddleware

from models import model, strong_model

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
CORPUS_PATH = DATA_DIR / "sherlock_homes.txt"

def build_prompts() -> tuple[str, str]:
    return (
        """You get a chapter of a Sherlock Holmes story. Scan it for clues the 
        detective mentions but never actually explains. Return a list of those 
        clues, one per line, with a brief explanation of why.""",
        """You get a file containing the text of a Sherlock Holmes story. Split 
        it into sections (divided by '=== CHAPTER N ===') and run the scanner 
        on each section. For each section, return the section header and the 
        scanner's findings."""
    )


SCANNER_PROMPT, MAIN_PROMPT = build_prompts()

section_scanner = {
    "name": "section-scanner",
    "description": (
        "Scan one section of the corpus for whatever the scanner prompt "
        "asks for. Delegate one section per call."
    ),
    "system_prompt": SCANNER_PROMPT,
    "model": model,
}

agent = create_deep_agent(
    model=strong_model,
    middleware=[CodeInterpreterMiddleware()],
    system_prompt=MAIN_PROMPT,
    subagents=[section_scanner],
    backend=FilesystemBackend(root_dir=DATA_DIR, virtual_mode=True),
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Run a workflow to scan every section of sherlock_homes.txt and report what you find.",
            }
        ]
    },
    config={"recursion_limit": 100},
)
print(result["messages"][-1].text)
