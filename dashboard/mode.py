def demo_mode_enabled(setting: str | bool | None) -> bool:
    if isinstance(setting, bool):
        return setting
    return str(setting or "").strip().lower() in {"1", "true", "yes", "on"}
