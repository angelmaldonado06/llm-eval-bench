from systems.ask_my_pdf import AskMyPDF


REGISTRY = {
  "ask-my-pdf": {
    "adapter_class": AskMyPDF,
    "settings": {"root": "/Users/angelmaldonado/Documents/projects/ask-my-pdf"},
    "app_version": "v1",
    "description": "baseline",
    "dataset_path": "data/golden_v1.jsonl"
  }
}


def get(app_name: str) -> dict:
    """Look up one app's entry. Refuses unknown apps and entries without an app_version."""
    if app_name not in REGISTRY:
        raise ValueError(
            f"Unknown app '{app_name}'. Registered apps: {', '.join(REGISTRY)}"
        )

    entry = REGISTRY[app_name]

    if not entry.get("app_version"):
        raise ValueError(
            f"App '{app_name}' has no app_version in the registry. Add one (for example 'v1') before running."
        )

    return entry
