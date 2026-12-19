"""Common constraints for all model responses."""

import json
import logging
from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator, Field


def _positive_box(values):
    y0, x0, y1, x1 = values
    if y0 >= y1 or x0 >= x1:
        raise ValueError("Expected a positive-area [ymin, xmin, ymax, xmax] box")
    return values


Box = Annotated[
    list[Annotated[int, Field(ge=0, le=1000)]],
    Field(min_length=4, max_length=4),
    AfterValidator(_positive_box),
]


@dataclass(frozen=True)
class BoxPrompt:
    """Keep identity information separate from the model's coordinate convention."""

    template: str
    plan: dict | None = None

    def render(self, *, xyxy=False):
        order = "[xmin, ymin, xmax, ymax]" if xyxy else "[ymin, xmin, ymax, xmax]"
        prompt = self.template.replace("{order}", order)
        if self.plan is None:
            return prompt
        plan = swap_axes(self.plan) if xyxy else self.plan
        data = (
            json.dumps(plan)
            if xyxy
            else json.dumps(plan, ensure_ascii=False, separators=(",", ":"))
        )
        return prompt.replace("{plan}", data)


def swap_axes(data):
    """Convert native XYXY to internal YXYX or vice versa without mutating a plan."""
    if isinstance(data, list):
        return [swap_axes(item) for item in data]
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            if key == "box_2d":
                if not isinstance(value, list) or len(value) != 4:
                    raise ValueError("Expected a box with four coordinates")
                a, b, c, d = value
                result[key] = [b, a, d, c]
            else:
                result[key] = swap_axes(value)
        return result
    return data


def request(generate, parts, schema, *, function=None, validate=None):
    """Allow one correction of a malformed prediction, separately from transport retries."""
    for attempt in range(2):
        try:
            result = generate(parts, schema, function)
            if validate:
                validate(result)
            return result
        except ValueError as exc:
            if attempt:
                raise ValueError(f"Invalid {schema.__name__}: {exc}") from exc
            logging.getLogger(__name__).warning("Retrying invalid %s", schema.__name__)
            parts = [*parts, f"Correct the previous format error: {str(exc)[:400]}"]
