from functools import lru_cache


@lru_cache()
def load_agent_config() -> dict:
    import os
    import yaml
    cwd = os.getcwd()
    full_path = os.path.join(cwd, "config", "agents.yaml")

    with open(full_path, "r") as file:
        return yaml.safe_load(file)