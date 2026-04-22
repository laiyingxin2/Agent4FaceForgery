from abc import ABC, abstractmethod


class AbstractAgent(ABC):
    def __init__(self, args, agent_id):
        self.args = args
        self.agent_id = agent_id
        self.k_tokens = 0.0

    @abstractmethod
    def act(self, *a, **kw):
        ...
