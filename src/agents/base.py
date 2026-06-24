from typing import Dict, Any, Optional
import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

class BaseAgent:
    """
    Base class representing an Agent microservice utilizing JSON-RPC 2.0 communication.
    """
    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(name)

    def format_jsonrpc_request(self, method: str, params: Dict[str, Any], msg_id: int) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
            "id": msg_id
        }

    def format_jsonrpc_response(self, result: Dict[str, Any], msg_id: int) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "result": result,
            "id": msg_id
        }

    def format_jsonrpc_error(self, code: int, message: str, msg_id: Optional[int] = None) -> Dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "error": {
                "code": code,
                "message": message
            },
            "id": msg_id
        }

    def process(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """
        Processes an incoming message. Must be overridden by subclasses.
        """
        raise NotImplementedError("Agents must implement process() method.")
