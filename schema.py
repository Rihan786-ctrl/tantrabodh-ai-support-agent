from pydantic import BaseModel, Field
from typing import List, Literal

class Source(BaseModel):
    document: str = Field(description="The name of the markdown file used.")
    passage: str = Field(description="Relevant excerpt or passage identifier.")

class ResolutionResponse(BaseModel):
    classification: Literal["answerable", "requires clarification", "requires escalation", "out of scope"] = Field(description="The triage classification of the request.")
    answer: str = Field(description="The suggested response or safe failure message.")
    # Notice: default=[] has been removed to FORCE the model to generate this field
    sources: List[Source] = Field(description="List of sources used to generate the answer. Must contain at least one item for answerable queries.")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0.")
    requires_human: bool = Field(description="True if the issue needs human intervention.")
    reason: str = Field(description="Brief explanation of the classification or action taken.")