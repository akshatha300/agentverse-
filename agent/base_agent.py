from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    """Abstract Base Class for all autonomous sub-agents in the system."""

    def __init__(self, name: str, role: str, description: str):
        self.name = name
        self.role = role
        self.description = description

    @abstractmethod
    def execute_task(self, task_input: Any, **kwargs) -> dict[str, Any]:
        """Executes the specific agent task and returns structured output."""

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name='{self.name}' role='{self.role}'>"
