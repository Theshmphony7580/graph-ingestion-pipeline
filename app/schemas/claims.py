from pydantic import BaseModel


class Claim(BaseModel):
    id: str
    text: str
