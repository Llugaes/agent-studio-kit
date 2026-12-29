# Agent Studio Kit

Use `leap-agent-studio-runtime` to run agents inside a Python application. The application registers its own tools and models, supplies authorized conversation history and owns its database. Each project starts with an empty tool catalog.

## Install

Requires Python 3.12 or later.

```sh
python -m pip install "leap-agent-studio-runtime==3.0.0"
```

For applications, add `"leap-agent-studio-runtime==3.0.0"` to `[project].dependencies` in `pyproject.toml`. To upgrade, change the version, refresh your dependency lock if you use one, then install the project. Use the `postgres` extra for a PostgreSQL session store.

The Python import is `agent_runtime`. If another distribution already supplies this module, replace its dependency, refresh your lock file and install into a fresh environment. Both distributions would write to the same files.

## Start a conversation

```python
import asyncio
import os

from agent_runtime import Definition, ModelOptions, Project, ToolOptions, agentic

project = Project("inventory-v1")
project.register_model("chat", os.environ["MODEL_BASE_URL"], os.environ["MODEL_NAME"], os.environ["MODEL_API_KEY"])

async def inventory() -> dict:
    """Replace with the application's authorized inventory query."""
    return {"items_in_stock": 27}

project.register_tool("inventory", "Inventory", "Read the current inventory", inventory, access="read")
agent = project.runtime(
    Definition(
        name="Inventory assistant",
        purpose="Answer stock questions",
        model="chat",
        blocks=[{"id": "rules", "title": "Source", "text": "Use inventory for all stock counts."}],
        abilities=[project.catalog()["inventory"]],
    ),
    options=agentic(
        turn_timeout_s=90,
        model=ModelOptions(timeout_s=25),
        tools=ToolOptions(timeout_s=8, business_calls=2, helper_calls=2),
    ),
)

result = asyncio.run(agent.ask("How many items are in stock?"))
print(result["answer"])
```

Use an OpenAI-compatible Chat Completions base URL, including the API version path. You can also register a callable with `project.register_provider` to inject your own transport.

## Try the examples offline

From a source checkout, install the package and run the two examples with local providers and temporary SQLite databases.

```sh
python -m pip install .
python examples/first_agent.py
python examples/segmented_history.py
```

[First agent](https://github.com/Llugaes/agent-studio-kit/blob/main/examples/first_agent.py) registers an inventory tool, sets a per-tool timeout, and reads a specific field from a large result.

[Segmented history](https://github.com/Llugaes/agent-studio-kit/blob/main/examples/segmented_history.py) keeps the first and latest six turns intact, sends older answers to a background worker in blocks of twelve and reuses summaries. The application supplies only authorized history and scopes the cache to the authorized view. Start the worker alongside the app and cancel it on shutdown.

## Develop and release

```sh
python -I -m unittest discover -s tests -p "*_test.py"
```

Set the package version in `src/agent_runtime/__init__.py`. Update the installation example and push a matching `vX.Y.Z` tag on the reviewed commit. GitHub Actions builds the wheel from the source archive, runs the tests and examples on the installed wheel and publishes the same artifacts using PyPI Trusted Publishing.
