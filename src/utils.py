"""Generic helper utilities for the project."""


def get_project_path() -> str:
    return __file__.rsplit("src", 1)[0]
