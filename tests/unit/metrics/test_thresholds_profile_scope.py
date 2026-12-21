"""Regresiones de ``ThresholdConfig``: perfiles con ámbito, validación y sincronización."""

import asyncio

import pytest

from pypex.metrics.thresholds import (
    GENERIC_THRESHOLDS,
    THRESHOLD_PROFILES,
    ThresholdConfig,
    get_threshold_config,
    reset_threshold_config,
)
from pypex.services.config_service import get_config


class TestProfileScope:
    def test_scope_changes_resolution_but_not_active_profile(self):
        config = get_threshold_config()
        normal = config.get_thresholds("cyclomatic_complexity")["high"]

        with config.profile_scope("strict"):
            scoped = config.get_thresholds("cyclomatic_complexity")["high"]
            assert config.active_profile == "normal"
            assert config.effective_profile == "strict"

        assert scoped < normal
        assert config.effective_profile == "normal"
        assert get_config().get("thresholds_profile") == "normal"

    def test_scope_is_restored_after_exception(self):
        config = get_threshold_config()

        with pytest.raises(RuntimeError), config.profile_scope("permissive"):
            raise RuntimeError

        assert config.effective_profile == "normal"

    def test_none_scope_keeps_current_profile(self):
        config = get_threshold_config()
        config.set_active_profile("strict")

        with config.profile_scope(None):
            assert config.effective_profile == "strict"

    def test_invalid_scope_falls_back_to_normal(self):
        config = get_threshold_config()
        config.set_active_profile("strict")

        with config.profile_scope("extreme"):
            assert config.effective_profile == "normal"

        assert config.active_profile == "strict"

    def test_scopes_are_isolated_between_async_tasks(self):
        config = get_threshold_config()

        async def read(profile):
            with config.profile_scope(profile):
                await asyncio.sleep(0)
                return config.effective_profile

        async def run():
            return await asyncio.gather(read("strict"), read("permissive"), read(None))

        assert asyncio.run(run()) == ["strict", "permissive", "normal"]

    def test_explicit_profile_argument_does_not_mutate(self):
        config = get_threshold_config()

        strict = config.get_thresholds("cyclomatic_complexity", profile="strict")

        assert config.active_profile == "normal"
        assert strict["high"] < config.get_thresholds("cyclomatic_complexity")["high"]

    def test_multiplier_follows_scope(self):
        config = get_threshold_config()

        with config.profile_scope("permissive"):
            assert config.get_profile_multiplier() == pytest.approx(1.5)
        assert config.get_profile_multiplier() == pytest.approx(1.0)


class TestGenericThresholds:
    def test_generic_high_is_15(self):
        assert GENERIC_THRESHOLDS == {"low": 5.0, "medium": 10.0, "high": 15.0}

    def test_unknown_metric_uses_generic_copy(self):
        config = ThresholdConfig()
        thresholds = config.get_default_thresholds("does_not_exist")
        thresholds["high"] = 999

        assert config.get_default_thresholds("does_not_exist")["high"] == 15.0

    def test_profiles_constant(self):
        assert THRESHOLD_PROFILES == ("strict", "normal", "permissive")


class TestValidation:
    @pytest.mark.parametrize(
        "thresholds",
        [
            {"low": 10, "medium": 5, "high": 20},
            {"low": 1, "medium": 5, "high": 2},
            {"low": 1, "medium": float("inf"), "high": 20},
            {"low": False, "medium": 5, "high": 20},
            {"low": 1, "high": 20},
        ],
    )
    def test_invalid_thresholds_are_rejected(self, thresholds):
        with pytest.raises(ValueError):
            get_threshold_config().set_thresholds("cyclomatic_complexity", thresholds)

    def test_equal_levels_are_allowed(self):
        get_threshold_config().set_thresholds(
            "cyclomatic_complexity", {"low": 5, "medium": 5, "high": 5}
        )

        assert get_threshold_config().get_thresholds("cyclomatic_complexity")["high"] == 5


class TestSynchronization:
    def test_set_active_profile_updates_config(self):
        get_threshold_config().set_active_profile("permissive")

        assert get_config().get("thresholds_profile") == "permissive"

    def test_config_change_updates_active_profile(self):
        get_config().set("thresholds_profile", "strict")

        assert get_threshold_config().active_profile == "strict"

    def test_reset_threshold_config(self):
        config = get_threshold_config()
        config.set_active_profile("strict")
        config._get_metric_registry()

        reset_threshold_config()

        assert config.active_profile == "normal"
        assert config._config_service is None
        assert config._metric_registry is None

    def test_replaced_config_singleton_is_refetched(self):
        from pypex.services.config_service import ConfigService

        config = get_threshold_config()
        config._get_config_service()
        ConfigService._instance = None
        fresh = ConfigService()

        assert config._get_config_service() is fresh
