from pydantic import BaseModel


class OpenAppSchema(BaseModel):
    app_name: str