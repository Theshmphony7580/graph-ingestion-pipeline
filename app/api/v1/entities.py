from pydantic import BaseModel, Field


class ExtractedEntity(BaseModel):

    name: str = Field(min_length=1)

    entity_type: str


class ExtractedClaim(BaseModel):

    subject: str

    predicate: str

    object: str

    evidence: str = Field(min_length=1)


class ExtractionResult(BaseModel):

    entities: list[ExtractedEntity]

    claims: list[ExtractedClaim]