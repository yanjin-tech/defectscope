"""Data contracts shared by the DefectScope CLI, pipeline and API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    image_filename: Optional[str] = None
    pixel_size_angstrom: Optional[float] = None
    elements: List[str] = Field(default_factory=list)
    composition: Optional[str] = None
    imaging_mode: str = "HAADF"
    candidate_cifs: List[str] = Field(default_factory=list)
    candidate_library: Optional[str] = None
    candidate_cif_base64: Optional[str] = None
    candidate_filename: Optional[str] = None
    space_group: Optional[int] = None
    zone_axes: List[str] = Field(default_factory=list)
    run_siren: bool = True
    siren_supercell: List[int] = Field(default_factory=lambda: [2, 2, 2])
    output_root: Optional[str] = None
    image_id: Optional[str] = None

    @model_validator(mode="after")
    def _one_image(self) -> "RunRequest":
        if not self.image_path and not self.image_base64:
            raise ValueError("either image_path or image_base64 is required")
        if self.pixel_size_angstrom is not None and self.pixel_size_angstrom <= 0:
            raise ValueError("pixel_size_angstrom must be positive")
        if len(self.siren_supercell) != 3 or any(int(x) < 1 for x in self.siren_supercell):
            raise ValueError("siren_supercell must be three positive integers")
        return self


class CandidateScore(BaseModel):
    id: str
    source: str
    composition: Optional[str] = None
    zone_axis: Optional[str] = None
    score: Optional[float] = None
    lattice_error: Optional[float] = None
    pattern_score: Optional[float] = None
    lattice_lengths_angstrom: List[float] = Field(default_factory=list)
    lattice_angle_deg: Optional[float] = None
    notes: List[str] = Field(default_factory=list)


class SirenResult(BaseModel):
    ok: bool
    summary: Optional[Dict[str, Any]] = None
    input_path: Optional[str] = None
    output_path: Optional[str] = None
    error: Optional[str] = None


class RunResult(BaseModel):
    run_id: str
    status: str
    request: Dict[str, Any]
    warnings: List[str] = Field(default_factory=list)
    image_metrics: Dict[str, Any] = Field(default_factory=dict)
    image_lattice: Optional[Dict[str, Any]] = None
    observed: Optional[Dict[str, Any]] = None
    candidates: List[CandidateScore] = Field(default_factory=list)
    selected_candidate: Optional[str] = None
    siren: Optional[SirenResult] = None
    artifacts: Dict[str, str] = Field(default_factory=dict)
