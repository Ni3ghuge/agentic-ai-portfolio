"""Create the saved LLM outputs for the lab: python -m app.lab.prepare

Needed only after changing the lab documents or questions. Existing entries are kept.
"""

import asyncio
import json

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.lab.chunkers import sentences
from app.lab.data import CACHE_PATH, DOCS, QUESTIONS, digest
from app.llm import get_llm, retry_rate_limit

BATCH = 8


class Splits(BaseModel):
    starts: list[int] = Field(description="Number of the first sentence of each topic")


class Variant(BaseModel):
    id: str
    rewrite: str = Field(description="The question rewritten as one clear, specific search query")
    multi: list[str] = Field(description="Exactly 3 different phrasings of the question")
    hyde: str = Field(description="A short made-up policy passage (1-2 sentences) that would answer the question")


class Variants(BaseModel):
    items: list[Variant]


async def structured(schema: type[BaseModel], system: str, user: str):
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    return await retry_rate_limit(lambda: get_llm().with_structured_output(schema).ainvoke(messages), retries=4)


async def main() -> None:
    old = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {"chunks": {}, "queries": {}}
    new: dict = {"chunks": {}, "queries": {}}

    for source, doc in DOCS.items():
        key = digest(doc)
        if key not in old["chunks"]:
            units = sentences(doc)
            numbered = "\n".join(f"{i}. {u.text}" for i, u in enumerate(units))
            result = await structured(
                Splits,
                "Split this document into chunks for a search system. Each chunk must cover ONE topic that makes "
                "sense when read alone, usually 2 to 6 sentences. Return the sentence number where each chunk starts.",
                numbered,
            )
            old["chunks"][key] = {"source": source, "starts": sorted({s for s in result.starts if 0 < s < len(units)})}
            print(f"{source}: {len(old['chunks'][key]['starts']) + 1} chunks")
        new["chunks"][key] = old["chunks"][key]

    missing = [q for q in QUESTIONS if digest(q["q"]) not in old["queries"]]
    for i in range(0, len(missing), BATCH):
        batch = {q["id"]: q["q"] for q in missing[i : i + BATCH]}
        result = await structured(
            Variants,
            "You improve search queries for the internal policy documents of a retail company. "
            "Keep codes such as W-123 unchanged. Return one item per question, with the same id.",
            json.dumps(batch),
        )
        for item in result.items:
            if item.id in batch:
                item.multi = [m for m in item.multi if m.strip()][:3]
                old["queries"][digest(batch[item.id])] = {"question": batch[item.id], **item.model_dump(exclude={"id"})}
        print(f"queries: {min(i + BATCH, len(missing))}/{len(missing)}")
    new["queries"] = {digest(q["q"]): old["queries"][digest(q["q"])] for q in QUESTIONS}

    CACHE_PATH.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("Saved", CACHE_PATH.name)


if __name__ == "__main__":
    asyncio.run(main())
