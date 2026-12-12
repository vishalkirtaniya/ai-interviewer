from ai_interviewer.api.schemas.py import StepOut


class OutsideCorpusError(ValueError):
    """
    Retrieval abstained because the job is outside the course corpus
    """


class ApiError(Exception):
    def __init__(self, status: int, detail: str, code: str, step: StepOut | None = None):
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.code = code
        self.step = step
