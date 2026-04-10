from __future__ import annotations

from typing import Dict


class DomainRouter:
    """
    Lightweight domain/subdomain router.
    """

    def route(self, query: str) -> Dict:
        q = (query or "").lower()

        if any(k in q for k in ["computer vision", "vision", "visual", "image", "images", "video", "segmentation", "detection"]):
            return {
                "subdomain": "computer vision",
                "keywords": ["computer vision", "vision", "visual", "image", "images", "video", "segmentation", "detection"],
            }

        if any(k in q for k in ["robot", "robotics", "navigation", "locomotion", "control"]):
            return {
                "subdomain": "robotics",
                "keywords": ["robot", "robotics", "navigation", "locomotion", "control"],
            }

        if any(k in q for k in ["finance", "economics", "economic", "trading", "portfolio", "asset", "stock", "market", "pricing"]):
            return {
                "subdomain": "finance and economics",
                "keywords": ["finance", "economics", "economic", "trading", "portfolio", "asset", "stock", "market", "pricing"],
            }

        if any(k in q for k in ["offline rl", "offline reinforcement learning", "batch rl"]):
            return {
                "subdomain": "offline reinforcement learning",
                "keywords": ["offline rl", "offline reinforcement learning", "batch rl"],
            }

        if any(k in q for k in ["multi agent", "multi-agent", "marl", "agents", "coordination", "communication"]):
            return {
                "subdomain": "multi-agent reinforcement learning",
                "keywords": ["multi agent", "multi-agent", "marl", "agents", "coordination", "communication"],
            }

        if any(k in q for k in ["traffic", "signal control", "intersection"]):
            return {
                "subdomain": "traffic signal control",
                "keywords": ["traffic", "signal control", "intersection", "traffic signal"],
            }

        return {
            "subdomain": "general",
            "keywords": [],
        }