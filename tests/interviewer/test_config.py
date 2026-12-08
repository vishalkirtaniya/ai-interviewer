import pytest  # test framework

from ai_interviewer.config import Settings  # the class under test (fresh instances for bad inputs)
from ai_interviewer.enums import Difficulty  # enum used to check weight coverage


def test_defaults_are_valid():  # the default settings must load without errors
    Settings()  # creating it runs all the validation


def test_weights_cover_every_difficulty():  # no difficulty may be missing a weight
    s = Settings()  # default settings
    assert set(s.DIFFICULTY_WEIGHTS) == set(Difficulty)  # keys equal the enum members


def test_weights_are_read_only():  # nobody can edit weights at runtime
    s = Settings()  # default settings
    with pytest.raises(TypeError):  # a read-only mapping rejects assignment
        s.DIFFICULTY_WEIGHTS[Difficulty.EASY] = 9  # attempted edit


def test_settings_are_frozen():  # attributes cannot be reassigned
    s = Settings()  # default settings
    with pytest.raises(Exception):  # frozen dataclass raises on assignment
        s.QUESTION_COUNT = 5  # attempted edit


def test_min_above_max_rejected():  # inverted rubric range must fail
    with pytest.raises(ValueError):  # expect a startup error
        Settings(MIN_RUBRIC_POINTS_PER_QUESTION=6, MAX_RUBRIC_POINTS_PER_QUESTION=5)  # invalid


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])  # thresholds outside (0, 1]
def test_bad_threshold_rejected(bad):  # each bad value must fail
    with pytest.raises(ValueError):  # expect a startup error
        Settings(PASS_THRESHOLD=bad)  # invalid threshold


def test_missing_api_key_gives_clear_error():  # the key check happens at use time
    s = Settings(OPENROUTER_API_KEY="")  # simulate a missing key
    with pytest.raises(RuntimeError):  # expect a clear runtime error
        s.require_api_key()  # the call that should fail
