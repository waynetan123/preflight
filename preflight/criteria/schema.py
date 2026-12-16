"""The structure of a rules file. Checks that need the scene or the registry are in loader.py."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from .registry import TagName

NonEmpty = Annotated[str, Field(min_length=1)]
OnViolation = Literal["block", "modify", "warn"]


class Strict(BaseModel):
    model_config = {"extra": "forbid"}


class Horizon(Strict):
    settle_s: float = Field(1.0, gt=0, le=10)  # the rollout always runs this long after the motion
    # If the scene still moves after settle_s, the rollout goes on until it is at rest, up to this long after the
    # motion. If it still moves then, comes_to_rest blocks: the end state is not known.
    max_settle_s: float = Field(5.0, gt=0, le=20)

    @model_validator(mode="after")
    def _max_not_below_settle(self) -> Horizon:
        if self.max_settle_s < self.settle_s:
            raise ValueError("max_settle_s must not be below settle_s")
        return self


class HumanModel(Strict):
    """Which body region each `human` body is, for per-region limits."""

    profile: NonEmpty | None = None  # a key of catalogue.REGION_PROFILES
    prefix: str = ""  # put before every pattern of the profile, e.g. "human_"
    # Body-name pattern -> region. Overrides the profile; full body names, no prefix added.
    regions: dict[NonEmpty, NonEmpty] = {}


class CriteriaConfig(Strict):
    params: dict[str, dict[str, Any]] = {}
    on_violation: dict[str, OnViolation] = {}


class ExemptionObjects(Strict):
    tag: TagName


class ExemptionEntry(Strict):
    tool: NonEmpty
    relax: NonEmpty
    objects: ExemptionObjects
    replace_with: dict[str, dict[str, Any]] = Field(min_length=1)


class RulesFile(Strict):
    version: Literal[1]
    scene: NonEmpty  # relative to the rules file
    horizon: Horizon = Horizon()
    tags: dict[TagName, list[NonEmpty]]  # tag -> body-name patterns (fnmatch)
    human_model: HumanModel = HumanModel()
    criteria: CriteriaConfig = CriteriaConfig()
    exemptions: list[ExemptionEntry] = []
